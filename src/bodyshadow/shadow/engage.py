"""Engagement units, the ball carrier's progress and the situation covariates (phase 7c).

Pre-registered in `docs/phase7c_analysis_plan.md` (§1). A **unit** is an `on_ball_engagement` event
of a subtype in `engage.subtypes` (or `engage.subtype_arm`), taken at `f0`, the even (5 Hz) frame
nearest `frame_start` (ties to the earlier one). The engager is the event's `player_id`, the
carrier its `player_in_possession_id`.

Every candidate keeps a row; `drop_reason` is null for kept units and otherwise names the first rule
that removed it, in `DROP_REASONS` order, so the results can count each step.

**Outcome** (`ball_progress`): the forward change of `frame_labels.ball_x_cm` (attack-normalised:
toward the defending goal is +x for both teams and halves) from `f0` to `f1`, the earliest of the
horizon, the last frame before a stoppage (no label) or a possession change (another attacking
team), and the period end (frames missing from `frame_labels`). A missing ball at an endpoint is
replaced by the nearest non-null frame inside `[f0, f1]` within `engage.ball_gap_s`.

Provider fields are **outcomes or descriptors only**: `assert_no_provider_fields` guards every
design matrix (the O10 rule, `00_data_source.md`).
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.io import coords
from bodyshadow.io.schemas import ENGAGE_DROP_REASONS
from bodyshadow.surrogate.kinematics import kinematics
from bodyshadow.surrogate.targets import relative_facing

CM_PER_M = 100.0
DROP_REASONS = tuple(ENGAGE_DROP_REASONS)
# never a covariate: provider judgements and descriptors of the engagement (O10)
PROVIDER_FIELDS = (
    "force_backward", "beaten_by_possession", "beaten_by_movement", "stop_possession_danger",
    "reduce_possession_danger", "pressing_chain", "pressing_chain_end_type", "goal_side_start",
    "angle_of_engagement", "interplayer_distance_start_m", "lead_to_shot", "lead_to_goal",
    "xthreat", "xpass_completion", "high_pass", "pass_outcome", "possession_danger", "targeted",
    "received", "dangerous",
)  # fmt: skip
PROVIDER_PREFIXES = ("beaten_", "xloss_", "pressing_chain", "xthreat", "lead_to_")
EVENT_COLS = (
    "event_id", "event_type", "event_subtype", "period", "frame_start", "player_id", "team_id",
    "player_in_possession_id", "force_backward",
)  # fmt: skip


def assert_no_provider_fields(columns) -> None:
    """Raise if any design-matrix column is a provider outcome or descriptor."""
    bad = [
        c
        for c in columns
        if c in PROVIDER_FIELDS or any(str(c).startswith(p) for p in PROVIDER_PREFIXES)
    ]
    if bad:
        raise ValueError(f"provider fields in a design matrix (O10): {bad}")


def unit_frame(frame_start: pl.Expr, step: int) -> pl.Expr:
    """The `step`-multiple nearest `frame_start`, ties to the earlier one."""
    return ((frame_start + (step - 1) // 2) // step * step).cast(pl.Int32)


def candidates(events: pl.DataFrame, players: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Engagement events of the configured subtypes, with `f0`, carrier and the first drop rule."""
    e = cfg.engage
    step = int(cfg.data.tracking_fps) // int(cfg.stream.subsample_hz)
    subtypes = [*e.subtypes, *e.subtype_arm]
    roster = players.select(
        "player_id", "team_id", pl.col("is_gk").fill_null(False), "position_group"
    )
    out = (
        events.select(EVENT_COLS)
        .filter(
            (pl.col("event_type").cast(pl.String) == "on_ball_engagement")
            & pl.col("event_subtype").cast(pl.String).is_in(subtypes)
        )
        .select(
            "event_id",
            pl.col("period").cast(pl.Int8),
            unit_frame(pl.col("frame_start"), step).alias("frame"),
            "player_id",
            pl.col("player_in_possession_id").alias("carrier_id"),
            pl.col("event_subtype").cast(pl.String).alias("subtype"),
            "force_backward",
        )
        .join(roster, on="player_id", how="left")
        .join(
            roster.select("player_id", pl.col("team_id").alias("carrier_team_id")),
            left_on="carrier_id",
            right_on="player_id",
            how="left",
        )
    )
    outfield = (
        pl.col("team_id").is_not_null()
        & pl.col("carrier_team_id").is_not_null()
        & (pl.col("team_id") != pl.col("carrier_team_id"))
        & ~pl.col("is_gk").fill_null(True)
    )
    return out.with_columns(
        pl.when(outfield).then(None).otherwise(pl.lit(DROP_REASONS[0])).alias("drop_reason")
    ).drop("is_gk")


# --------------------------------------------------------------------------- labels and outcome


@dataclass(frozen=True)
class LabelIndex:
    """One match's `frame_labels` as dense arrays on the `step` grid (missing frame = no label)."""

    first: int
    step: int
    team: np.ndarray  # attacking team id, -1 = no label
    ball_x: np.ndarray  # metres, attack-normalised, NaN = missing
    possession: np.ndarray  # -1 = no label
    sequence: np.ndarray  # -1 = no label

    def pos(self, frame: np.ndarray) -> np.ndarray:
        """Grid position of each frame; -1 when outside the grid."""
        p = (np.asarray(frame, np.int64) - self.first) // self.step
        return np.where((p >= 0) & (p < self.team.size), p, -1)


def label_index(labels: pl.DataFrame, step: int) -> LabelIndex:
    f = labels["frame"].to_numpy().astype(np.int64)
    first = int(f.min())
    n = int((f.max() - first) // step + 1)
    p = (f - first) // step

    def dense(col: str, fill, dtype, scale: float = 1.0) -> np.ndarray:
        out = np.full(n, fill, dtype)
        vals = labels[col].cast(pl.Float64).fill_null(np.nan).to_numpy() / scale
        if np.issubdtype(dtype, np.integer):
            vals = np.where(np.isnan(vals), fill, vals)
        out[p] = vals.astype(dtype)
        return out

    return LabelIndex(
        first=first,
        step=step,
        team=dense("attacking_team_id", -1, np.int64),
        ball_x=dense("ball_x_cm", np.nan, np.float64, CM_PER_M),
        possession=dense("possession_id", -1, np.int64),
        sequence=dense("sequence_id", -1, np.int64),
    )


def ball_progress(
    idx: LabelIndex, frames: np.ndarray, teams: np.ndarray, horizon_s: float, cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """`(progress_m, truncated)` per unit; progress NaN when the label or the ball is missing.

    `teams` is the carrier's (attacking) team. Rows whose `f0` label is not that team get NaN.
    """
    hz = float(cfg.stream.subsample_hz)
    n_h = int(round(float(horizon_s) * hz))
    gap = int(round(float(cfg.engage.ball_gap_s) * hz))
    pos = idx.pos(frames)
    prog = np.full(pos.size, np.nan)
    trunc = np.zeros(pos.size, bool)
    for i, (p, team) in enumerate(zip(pos, np.asarray(teams), strict=True)):
        if p < 0 or idx.team[p] != team:
            continue
        stop = min(p + n_h, idx.team.size - 1)
        run = idx.team[p + 1 : stop + 1] == team
        k = int(np.argmin(run)) if not run.all() else run.size  # frames kept after f0
        end = p + k
        trunc[i] = end < p + n_h
        head = idx.ball_x[p : min(end, p + gap) + 1]
        tail = idx.ball_x[max(p, end - gap) : end + 1]
        ok0, ok1 = np.flatnonzero(np.isfinite(head)), np.flatnonzero(np.isfinite(tail))
        if ok0.size and ok1.size:
            prog[i] = tail[ok1[-1]] - head[ok0[0]]
    return prog, trunc


def lost_within(
    idx: LabelIndex, frames: np.ndarray, defending: np.ndarray, window_s: float, cfg: Config
) -> np.ndarray:
    """True when some label in `(f0, f0 + window]` has the engager's team attacking."""
    n_w = int(round(float(window_s) * float(cfg.stream.subsample_hz)))
    pos = idx.pos(frames)
    out = np.zeros(pos.size, bool)
    for i, (p, team) in enumerate(zip(pos, np.asarray(defending), strict=True)):
        if p >= 0:
            out[i] = bool((idx.team[p + 1 : p + n_w + 1] == team).any())
    return out


# --------------------------------------------------------------------------- covariates


def carrier_state(
    track: pl.DataFrame, units: pl.DataFrame, dirs: pl.DataFrame, cfg: Config
) -> pl.DataFrame:
    """Carrier position (normalised to the carrier's attack), speed and detection at `f0`.

    `track` is the match's tracking table (`period, frame, player_id, x_cm, y_cm, is_detected`)
    restricted to the carriers; speed comes from the Phase 6a kinematics on 10 fps positions.
    """
    pos = track.select(
        "period",
        "frame",
        "player_id",
        (pl.col("x_cm").cast(pl.Float32) / CM_PER_M).alias("x"),
        (pl.col("y_cm").cast(pl.Float32) / CM_PER_M).alias("y"),
        "is_detected",
    )
    kin = kinematics(pos, int(cfg.data.tracking_fps), cfg.surrogate)
    s = pl.col("raw_dir").cast(pl.Float32)
    return (
        units.select("event_id", "frame", "carrier_id", "carrier_team_id")
        .join(
            kin.select("frame", "player_id", "period", "x", "y", "speed", "is_detected"),
            left_on=["frame", "carrier_id"],
            right_on=["frame", "player_id"],
            how="inner",
        )
        .filter(pl.col("x").is_not_null())
        .join(
            dirs.rename({"team_id": "carrier_team_id"}),
            on=["period", "carrier_team_id"],
            how="left",
        )
        .select(
            "event_id",
            (pl.col("x") * s).alias("carrier_x_m"),
            (pl.col("y") * s).alias("carrier_y_m"),
            pl.col("speed").fill_nan(None).alias("carrier_speed"),
            pl.col("is_detected").alias("carrier_detected"),
        )
    )


DEFENDER_COLS = (
    "x_m", "y_m", "ball_x_m", "ball_y_m", "closing_speed_ball", "n_def_between_ball_goal",
    "ball_base_value",
)  # fmt: skip


def defender_rows(feats: pl.DataFrame, pred: pl.DataFrame) -> pl.DataFrame:
    """Per defender-frame: position, the 6a context and the usable 6b predictions."""
    return feats.select("frame", "player_id", "team_id", *DEFENDER_COLS).join(
        pred.filter(pl.col("usable")).select("frame", "player_id", "facing_cos_hat", "width_hat"),
        on=["frame", "player_id"],
        how="left",
    )


def placebo(defenders: pl.DataFrame, units: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """The engager's nearest outfield teammate to the carrier at >= `placebo_min_dist_m`, usable."""
    d_min = float(cfg.engage.placebo_min_dist_m)
    cand = units.select(
        "event_id", "frame", "player_id", "team_id", "carrier_x_m", "carrier_y_m"
    ).join(
        defenders.filter(pl.col("facing_cos_hat").is_not_null()).select(
            "frame",
            pl.col("player_id").alias("placebo_id"),
            "team_id",
            pl.col("x_m").alias("px"),
            pl.col("y_m").alias("py"),
            pl.col("facing_cos_hat").alias("placebo_facing_cos"),
        ),
        on=["frame", "team_id"],
        how="inner",
    )
    dx, dy = pl.col("px") - pl.col("carrier_x_m"), pl.col("py") - pl.col("carrier_y_m")
    dist = (dx**2 + dy**2).sqrt()
    return (
        cand.filter(pl.col("placebo_id") != pl.col("player_id"))
        .with_columns(dist.alias("placebo_dist_m"))
        .filter(pl.col("placebo_dist_m") >= d_min)
        .sort("placebo_dist_m")
        .group_by("event_id", maintain_order=True)
        .first()
        .select("event_id", "placebo_id", "placebo_facing_cos", "placebo_dist_m")
    )


def measured_facing(occ: pl.DataFrame, defenders: pl.DataFrame) -> pl.DataFrame:
    """Measured facing relative to the defender->ball direction (pose matches; usable bodies)."""
    rows = occ.select("frame", "player_id", "facing_cos", "facing_sin").join(
        defenders.select("frame", "player_id", "x_m", "y_m", "ball_x_m", "ball_y_m"),
        on=["frame", "player_id"],
        how="inner",
    )
    rel, _ = relative_facing(rows)
    return rows.select("frame", "player_id").with_columns(
        pl.Series("facing_measured_cos", rel).fill_nan(None)
    )


# --------------------------------------------------------------------------- assembly


@dataclass(frozen=True)
class MatchData:
    match_id: int
    events: pl.DataFrame
    players: pl.DataFrame
    labels: pl.DataFrame
    sequences: pl.DataFrame
    feats: pl.DataFrame
    pred: pl.DataFrame
    track: pl.DataFrame  # carriers only
    match_meta: pl.DataFrame
    occlusion: pl.DataFrame | None  # pose matches only


def engagement_units(md: MatchData, cfg: Config) -> pl.DataFrame:
    """Every candidate engagement of one match, with outcome, exposure, covariates and placebo."""
    e = cfg.engage
    step = int(cfg.data.tracking_fps) // int(cfg.stream.subsample_hz)
    units = candidates(md.events, md.players, cfg)
    idx = label_index(md.labels, step)
    f = units["frame"].to_numpy()
    p = idx.pos(f)
    carrier_team = units["carrier_team_id"].fill_null(-2).to_numpy()
    lab_team = np.where(p >= 0, idx.team[np.maximum(p, 0)], -1)
    units = units.with_columns(
        pl.Series("label_ok", lab_team == carrier_team),
        pl.Series("possession_id", np.where(p >= 0, idx.possession[np.maximum(p, 0)], -1)).cast(
            pl.Int32
        ),
        pl.Series("sequence_id", np.where(p >= 0, idx.sequence[np.maximum(p, 0)], -1)).cast(
            pl.Int32
        ),
    )

    dirs = coords.raw_directions_from_table(md.match_meta)
    car = carrier_state(md.track, units, dirs, cfg)
    defenders = defender_rows(md.feats, md.pred)
    eng = defenders.select(
        "frame",
        "player_id",
        pl.col("facing_cos_hat").alias("facing_cos"),
        "width_hat",
        pl.col("x_m").alias("ex"),
        pl.col("y_m").alias("ey"),
        pl.col("closing_speed_ball").alias("closing_speed"),
        pl.col("n_def_between_ball_goal").alias("n_def_between"),
        "ball_base_value",
    )
    units = units.join(car, on="event_id", how="left").join(
        eng, on=["frame", "player_id"], how="left"
    )
    if md.occlusion is not None and md.occlusion.height:
        units = units.join(
            measured_facing(md.occlusion, defenders), on=["frame", "player_id"], how="left"
        )
    else:
        units = units.with_columns(pl.lit(None, pl.Float32).alias("facing_measured_cos"))

    half_len = 0.5 * float(md.match_meta["pitch_length_m"][0])

    def d_goal(x: str, y: str) -> pl.Expr:  # to the defending goal's centre, normalised frame
        return ((pl.col(x) - half_len) ** 2 + pl.col(y) ** 2).sqrt()

    units = units.with_columns(
        ((pl.col("ex") - pl.col("carrier_x_m")) ** 2 + (pl.col("ey") - pl.col("carrier_y_m")) ** 2)
        .sqrt()
        .alias("dist_carrier_m"),
        (d_goal("ex", "ey") < d_goal("carrier_x_m", "carrier_y_m")).alias("goal_side"),
    )

    teams = units["carrier_team_id"].fill_null(-2).to_numpy()
    f = units["frame"].to_numpy()
    prog, trunc = ball_progress(idx, f, teams, float(e.horizon_s), cfg)
    arms = {h: ball_progress(idx, f, teams, float(h), cfg)[0] for h in e.horizon_arms_s}
    lost = lost_within(idx, f, units["team_id"].fill_null(-2).to_numpy(), e.lost_window_s, cfg)
    units = units.with_columns(
        pl.Series("progress_m", prog).fill_nan(None),
        pl.Series("progress_truncated", trunc),
        *[pl.Series(f"progress_{h:g}s_m", v).fill_nan(None) for h, v in arms.items()],
        pl.Series("lost_3s", lost),
    )

    drop = pl.col("drop_reason")
    for reason, ok in (
        ("label_mismatch", pl.col("label_ok")),
        ("carrier_missing", pl.col("carrier_x_m").is_not_null()),
        ("no_facing", pl.col("facing_cos").is_not_null()),
        ("ball_missing", pl.col("progress_m").is_not_null()),
    ):
        drop = pl.when(drop.is_null() & ~ok.fill_null(False)).then(pl.lit(reason)).otherwise(drop)
    units = units.with_columns(drop.alias("drop_reason"))

    plc = placebo(
        defenders,
        units.filter(pl.col("drop_reason").is_null()),
        cfg,
    )
    phase = md.sequences.select(
        "sequence_id", pl.col("phase_type").cast(pl.String).fill_null("fallback")
    )
    units = units.join(plc, on="event_id", how="left").join(phase, on="sequence_id", how="left")
    return finalise(units, md.match_id)


def finalise(units: pl.DataFrame, match_id: int) -> pl.DataFrame:
    f32 = [
        "facing_cos", "width_hat", "facing_measured_cos", "progress_m", "progress_3s_m",
        "progress_8s_m", "dist_carrier_m", "carrier_x_m", "carrier_y_m", "carrier_speed",
        "closing_speed", "ball_base_value", "placebo_facing_cos", "placebo_dist_m",
    ]  # fmt: skip
    return (
        units.with_columns(
            pl.lit(match_id, pl.Int32).alias("match_id"),
            pl.col(f32).cast(pl.Float32),
            pl.col("n_def_between").cast(pl.Int8),
        )
        .select(
            "match_id",
            "event_id",
            "period",
            "frame",
            "player_id",
            "carrier_id",
            "team_id",
            "possession_id",
            "sequence_id",
            pl.col("subtype").cast(pl.Categorical),
            pl.col("drop_reason").cast(pl.Categorical),
            *f32[:6],
            "progress_truncated",
            "lost_3s",
            "force_backward",
            "dist_carrier_m",
            "goal_side",
            "carrier_x_m",
            "carrier_y_m",
            "carrier_speed",
            "carrier_detected",
            "closing_speed",
            "n_def_between",
            pl.col("phase_type").cast(pl.Categorical),
            pl.col("position_group").cast(pl.String).cast(pl.Categorical),
            "ball_base_value",
            "placebo_id",
            "placebo_facing_cos",
            "placebo_dist_m",
        )  # fmt: skip
        .sort("frame", "event_id")
    )
