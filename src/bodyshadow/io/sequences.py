"""Sequences and possessions (phase 1).

A **sequence** is one SkillCorner phase of play: `sequence_id = phase_index`, with its frame range
and `team_in_possession_id` (the attacking team) from the `phases` table. SkillCorner already
splits phases on possession change, stoppages and period boundaries, and defines them only while
the ball is in play. We do not re-segment.

**Frame ownership.** Adjacent phases share their boundary frame (phase i ends on the frame phase
i+1 starts). Every frame belongs to exactly one sequence — the later one — so a sequence *owns*
`[frame_start, min(frame_end, next.frame_start - 1)]` (`owned_windows`). `frame_labels` and
`iter_by_sequence` both use this window, so no frame is ever processed twice.

A **possession** (`possession_id`) is a maximal run of consecutive sequences with the same attacking
team in the same period, broken when the gap to the previous sequence exceeds
`stream.possession_gap_frames`. Possession ids are assigned before micro-sequences (shorter than
`stream.min_sequence_frames`) are dropped, so ids can have gaps.

**`end_reason`**, the first that applies: `period_end` (last sequence of its period); `shot` (the
possession led to a shot and this is its last sequence); `stoppage` (the next sequence starts more
than `possession_gap_frames` later); `possession_loss` (the next sequence belongs to the other
team); `phase_change` (same team, contiguous).

**Tracking fallback** (`stream.fallback_enabled`). In-period frames outside every phase that look in
play (ball detected and on the pitch) are assigned to the team whose nearest player is within
`stream.fallback_control_radius_m` of the ball for at least `stream.fallback_min_frames`
consecutive frames; control is held until the other team establishes it or the stretch ends. A held
run spans the holding team's first to last *contact* (so passes between touches are included but
dead-ball time after the last touch is not), split where contacts are more than
`stream.possession_gap_frames` apart. Each piece becomes a sequence with `source = fallback` and
`sequence_id >= FALLBACK_ID_OFFSET`. It uses the
10 fps tracking file for every match (team control does not need pose-file precision).
"""

import numpy as np
import polars as pl

from bodyshadow.config import Config

FALLBACK_ID_OFFSET = 100_000
END_REASONS = ("period_end", "shot", "stoppage", "possession_loss", "phase_change")
_SEQ_COLS = [
    "match_id",
    "sequence_id",
    "period",
    "frame_start",
    "frame_end",
    "attacking_team_id",
    "phase_type",
    "lead_to_shot",
    "source",
]


def teams(match_meta: pl.DataFrame) -> tuple[int, int]:
    r = match_meta.row(0, named=True)
    return int(r["home_team_id"]), int(r["away_team_id"])


def period_frames(match_meta: pl.DataFrame, step: int = 1) -> pl.DataFrame:
    """Every `step`-th frame (multiples of `step`) inside each period: `(period i8, frame i32)`."""
    r = match_meta.row(0, named=True)
    parts = []
    for p in (1, 2):
        lo, hi = r[f"p{p}_start_frame"], r[f"p{p}_end_frame"]
        f = np.arange(-(-lo // step) * step, hi + 1, step, dtype=np.int32)
        parts.append(pl.DataFrame({"period": np.full(f.size, p, np.int8), "frame": f}))
    return pl.concat(parts)


def phase_sequences(phases: pl.DataFrame) -> pl.DataFrame:
    """The `phases` table as candidate sequences (one per phase)."""
    return phases.sort("phase_index").select(
        pl.col("match_id").cast(pl.Int32),
        pl.col("phase_index").cast(pl.Int32).alias("sequence_id"),
        pl.col("period").cast(pl.Int8),
        pl.col("frame_start").cast(pl.Int32),
        pl.col("frame_end").cast(pl.Int32),
        pl.col("team_in_possession_id").cast(pl.Int32).alias("attacking_team_id"),
        pl.col("phase_type").cast(pl.String),
        pl.col("lead_to_shot").fill_null(False),
        pl.lit("phase").alias("source"),
    )


def uncovered_frames(phases: pl.DataFrame, match_meta: pl.DataFrame) -> pl.DataFrame:
    """In-period frames not inside any phase: `(period, frame)`."""
    covered = (
        phases.select(pl.int_ranges("frame_start", pl.col("frame_end") + 1, dtype=pl.Int32))
        .explode("frame_start", empty_as_null=True)
        .rename({"frame_start": "frame"})
        .unique()
    )
    return period_frames(match_meta).join(covered, on="frame", how="anti").sort("frame")


def ball_control(
    tracking: pl.LazyFrame,
    ball: pl.LazyFrame,
    players: pl.DataFrame,
    frames: pl.DataFrame,
    match_meta: pl.DataFrame,
    cfg: Config,
) -> pl.DataFrame:
    """Per frame in `frames`: the team whose nearest player is within the control radius of the
    ball, else null. The ball must be detected and on the pitch."""
    meta = match_meta.row(0, named=True)
    half_l, half_w = meta["pitch_length_m"] * 50.0, meta["pitch_width_m"] * 50.0
    radius_cm = int(round(cfg.stream.fallback_control_radius_m * 100))
    keys = frames.select("frame").lazy()
    b = (
        ball.join(keys, on="frame", how="semi")
        .filter(
            pl.col("is_detected").fill_null(False)
            & (pl.col("x_cm").cast(pl.Float32).abs() <= half_l)
            & (pl.col("y_cm").cast(pl.Float32).abs() <= half_w)
        )
        .select(
            "frame",
            pl.col("x_cm").cast(pl.Int64).alias("bx"),
            pl.col("y_cm").cast(pl.Int64).alias("by"),
        )
    )
    dx = pl.col("x_cm").cast(pl.Int64) - pl.col("bx")
    dy = pl.col("y_cm").cast(pl.Int64) - pl.col("by")
    near = (
        tracking.join(keys, on="frame", how="semi")
        .filter(pl.col("x_cm").is_not_null() & pl.col("y_cm").is_not_null())
        .select("frame", "player_id", "x_cm", "y_cm")
        .join(players.lazy().select("player_id", "team_id"), on="player_id")
        .join(b, on="frame")
        .with_columns((dx * dx + dy * dy).alias("d2"))
        .group_by("frame")
        .agg(pl.col("team_id").sort_by(["d2", "player_id"]).first(), pl.col("d2").min())
        .filter(pl.col("d2") <= radius_cm * radius_cm)
        .select("frame", "team_id")
        .collect()
    )
    return frames.join(near, on="frame", how="left").sort("frame")


def fallback_sequences(control: pl.DataFrame, match_id: int, cfg: Config) -> pl.DataFrame:
    """Held-control runs of `ball_control` output → candidate sequences (`source = fallback`)."""
    min_frames = int(cfg.stream.fallback_min_frames)
    team = pl.col("team_id")
    c = (
        control.sort("frame")
        .with_columns(
            (
                (pl.col("frame").diff() != 1).fill_null(True)
                | pl.col("period").ne_missing(pl.col("period").shift())
            ).alias("new_stretch")
        )
        .with_columns(pl.col("new_stretch").cum_sum().alias("stretch"))
        .with_columns(
            (pl.col("new_stretch") | team.ne_missing(team.shift())).cum_sum().alias("run")
        )
        .with_columns(pl.len().over("run").alias("run_len"))
        .with_columns(
            pl.when(team.is_not_null() & (pl.col("run_len") >= min_frames)).then(team).alias("held")
        )
        .with_columns(pl.col("held").forward_fill().over("stretch"))
        .filter(pl.col("held").is_not_null())
    )
    held = pl.col("held")
    gap = int(cfg.stream.possession_gap_frames)
    out = (
        c.with_columns(
            (
                pl.col("stretch").ne_missing(pl.col("stretch").shift())
                | held.ne_missing(held.shift())
            )
            .cum_sum()
            .alias("seg")
        )
        .filter(team.eq_missing(held))  # the holding team's own contacts
        .with_columns(
            (
                pl.col("seg").ne_missing(pl.col("seg").shift())
                | (pl.col("frame").diff() > gap).fill_null(True)
            )
            .cum_sum()
            .alias("piece")
        )
        .group_by("piece")
        .agg(
            pl.col("period").first(),
            pl.col("frame").min().alias("frame_start"),
            pl.col("frame").max().alias("frame_end"),
            held.first().alias("attacking_team_id"),
        )
        .sort("frame_start")
        .with_row_index("k")
    )
    return out.select(
        pl.lit(match_id, dtype=pl.Int32).alias("match_id"),
        (pl.col("k").cast(pl.Int32) + FALLBACK_ID_OFFSET).alias("sequence_id"),
        pl.col("period").cast(pl.Int8),
        pl.col("frame_start").cast(pl.Int32),
        pl.col("frame_end").cast(pl.Int32),
        pl.col("attacking_team_id").cast(pl.Int32),
        pl.lit(None, dtype=pl.String).alias("phase_type"),
        pl.lit(False).alias("lead_to_shot"),
        pl.lit("fallback").alias("source"),
    )


def build_sequences(
    phase_seqs: pl.DataFrame,
    fallback: pl.DataFrame | None,
    match_meta: pl.DataFrame,
    cfg: Config,
) -> tuple[pl.DataFrame, dict]:
    """Candidates → the `sequences` table (possessions, end reasons, micro-sequences dropped)."""
    home, away = teams(match_meta)
    gap = int(cfg.stream.possession_gap_frames)
    parts = [phase_seqs.select(_SEQ_COLS)]
    if fallback is not None and fallback.height:
        parts.append(fallback.select(_SEQ_COLS))
    s = pl.concat(parts, how="vertical").sort(["frame_start", "sequence_id"])
    strangers = s.filter(~pl.col("attacking_team_id").is_in([home, away]))
    if strangers.height:
        bad = strangers["attacking_team_id"].unique().to_list()
        raise ValueError(f"attacking team not in match_meta: {bad}")

    att, period = pl.col("attacking_team_id"), pl.col("period")
    s = (
        s.with_columns(
            (pl.col("frame_start") - pl.col("frame_end").shift()).alias("prev_gap"),
            (pl.col("frame_start").shift(-1) - pl.col("frame_end")).alias("next_gap"),
        )
        .with_columns(
            (
                att.ne_missing(att.shift())
                | period.ne_missing(period.shift())
                | (pl.col("prev_gap") > gap).fill_null(True)
            ).alias("new_poss")
        )
        .with_columns(
            (pl.col("new_poss").cast(pl.Int32).cum_sum() - 1).alias("possession_id"),
            period.ne_missing(period.shift(-1)).alias("last_in_period"),
            pl.col("new_poss").shift(-1).fill_null(True).alias("last_in_poss"),
        )
        .with_columns(
            pl.when(pl.col("last_in_period"))
            .then(pl.lit("period_end"))
            .when(pl.col("lead_to_shot") & pl.col("last_in_poss"))
            .then(pl.lit("shot"))
            .when(pl.col("next_gap") > gap)
            .then(pl.lit("stoppage"))
            .when(att.ne_missing(att.shift(-1)))
            .then(pl.lit("possession_loss"))
            .otherwise(pl.lit("phase_change"))
            .alias("end_reason")
        )
    )
    n_frames = pl.col("frame_end") - pl.col("frame_start") + 1
    kept = s.filter(n_frames >= int(cfg.stream.min_sequence_frames))
    out = kept.select(
        pl.col("match_id").cast(pl.Int32),
        pl.col("sequence_id").cast(pl.Int32),
        pl.col("possession_id").cast(pl.Int32),
        period.cast(pl.Int8),
        pl.col("frame_start").cast(pl.Int32),
        pl.col("frame_end").cast(pl.Int32),
        att.cast(pl.Int32),
        pl.when(att == home).then(away).otherwise(home).cast(pl.Int32).alias("defending_team_id"),
        pl.col("phase_type").cast(pl.Categorical),
        pl.col("end_reason").cast(pl.Categorical),
        pl.col("source").cast(pl.Categorical),
    )
    fb = kept.filter(pl.col("source") == "fallback")
    stats = {
        "phases": int((s["source"] == "phase").sum()),
        "fallback_candidates": int((s["source"] == "fallback").sum()),
        "micro_dropped": s.height - kept.height,
        "sequences": out.height,
        "fallback_sequences": fb.height,
        "fallback_frames": int(fb.select(n_frames.sum()).item() or 0),
        "possessions": int(out["possession_id"].n_unique()),
    }
    return out, stats


def owned_windows(sequences: pl.DataFrame) -> pl.DataFrame:
    """Add `own_start, own_end`: the frames this sequence owns (the later sequence owns a shared
    boundary frame). `own_end < own_start` means the sequence owns no frame."""
    return sequences.sort(["frame_start", "sequence_id"]).with_columns(
        pl.col("frame_start").alias("own_start"),
        pl.min_horizontal(pl.col("frame_end"), pl.col("frame_start").shift(-1) - 1)
        .cast(pl.Int32)
        .alias("own_end"),
    )
