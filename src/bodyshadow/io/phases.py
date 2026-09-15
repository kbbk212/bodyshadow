"""Defensive-phase labels at 5 Hz → the `frame_labels` table (phase 1).

One row per even tracking frame inside a period (the instants where pose exists at
`pose_frame = 2.5 × frame`). Frames owned by a sequence carry its `sequence_id`, `possession_id`,
attacking/defending team and the ball, **normalised** so the attacking team attacks toward +x.
Frames owned by no sequence keep a row with every label and the ball null: they belong to neither
team's defensive phase ("defensive phase for team T at frame f" ≡ `defending_team_id == T`).

The ball comes from the pose file's 25 fps ball for pose matches when
`data.geometry_source == pose_file`, else from the tracking file's `ball` table.
"""

import polars as pl

from bodyshadow.config import Config
from bodyshadow.io import coords, sequences
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import BALL_ID

LABEL_HZ = 5


def label_step(cfg: Config) -> int:
    return int(cfg.data.tracking_fps) // LABEL_HZ


def uses_pose_geometry(cfg: Config, match_id: int) -> bool:
    return match_id in cfg.data.pose_match_ids and cfg.data.geometry_source == "pose_file"


def ball_5hz(cfg: Config, match_id: int) -> pl.LazyFrame:
    """Raw-oriented ball on the label frames: `(frame, x_cm, y_cm, z_cm, is_detected)`."""
    pq = cfg.paths.parquet_root
    if uses_pose_geometry(cfg, match_id):
        pose_step = int(cfg.data.pose_fps) // LABEL_HZ
        return (
            scan(pq, "pose_tracking", [match_id])
            .filter((pl.col("player_id") == BALL_ID) & (pl.col("pose_frame") % pose_step == 0))
            .select(
                (pl.col("pose_frame") * 2 // 5).cast(pl.Int32).alias("frame"),
                "x_cm",
                "y_cm",
                "z_cm",
                "is_detected",
            )  # fmt: skip
        )
    return (
        scan(pq, "ball", [match_id])
        .filter(pl.col("frame") % label_step(cfg) == 0)
        .select("frame", "x_cm", "y_cm", "z_cm", "is_detected")
    )


def owned_frame_rows(seqs: pl.DataFrame, step: int) -> pl.DataFrame:
    """Explode each sequence's owned window to its multiples of `step`."""
    w = sequences.owned_windows(seqs)
    first = (pl.col("own_start") + step - 1) // step * step
    frames = pl.int_ranges(first, pl.col("own_end") + 1, step, dtype=pl.Int32).alias("frame")
    return (
        w.with_columns(frames)
        .explode("frame", empty_as_null=True)  # a window owning no multiple of step -> no rows
        .drop_nulls("frame")
        .select("frame", "sequence_id", "possession_id", "attacking_team_id", "defending_team_id")
    )


def build_frame_labels(
    seqs: pl.DataFrame, ball: pl.LazyFrame, match_meta: pl.DataFrame, cfg: Config
) -> pl.DataFrame:
    step = label_step(cfg)
    match_id = int(match_meta["match_id"][0])
    dirs = coords.raw_directions_from_table(match_meta).rename({"team_id": "attacking_team_id"})
    b = ball.filter(pl.col("frame") % step == 0).collect()
    labelled = pl.col("sequence_id").is_not_null()
    sign = pl.col("raw_dir").cast(pl.Int16)
    out = (
        sequences.period_frames(match_meta, step)
        .join(owned_frame_rows(seqs, step), on="frame", how="left")
        .join(b, on="frame", how="left")
        .join(dirs, on=["period", "attacking_team_id"], how="left")
        .sort("frame")
    )
    return out.select(
        pl.lit(match_id, dtype=pl.Int32).alias("match_id"),
        "frame",
        "sequence_id",
        "possession_id",
        "attacking_team_id",
        "defending_team_id",
        pl.when(labelled).then(pl.col("x_cm") * sign).cast(pl.Int16).alias("ball_x_cm"),
        pl.when(labelled).then(pl.col("y_cm") * sign).cast(pl.Int16).alias("ball_y_cm"),
        pl.when(labelled).then(pl.col("z_cm")).cast(pl.Int16).alias("ball_z_cm"),
        pl.when(labelled).then(pl.col("is_detected")).alias("ball_detected"),
    )


def build_match_tables(cfg: Config, match_id: int) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """`sequences` + `frame_labels` for one match, from the raw-derived Parquet tables."""
    pq = cfg.paths.parquet_root
    phases = scan(pq, "phases", [match_id]).collect()
    meta = scan(pq, "match_meta", [match_id]).collect()
    fallback, fb_stats = None, {"uncovered_frames": 0}
    if cfg.stream.fallback_enabled:
        uncovered = sequences.uncovered_frames(phases, meta)
        players = scan(pq, "players", [match_id]).select("player_id", "team_id").collect()
        control = sequences.ball_control(
            scan(pq, "tracking", [match_id]), scan(pq, "ball", [match_id]), players, uncovered,
            meta, cfg,
        )  # fmt: skip
        fallback = sequences.fallback_sequences(control, match_id, cfg)
        fb_stats = {
            "uncovered_frames": uncovered.height,
            "uncovered_controlled_frames": int(control["team_id"].is_not_null().sum()),
        }
    seqs, stats = sequences.build_sequences(sequences.phase_sequences(phases), fallback, meta, cfg)
    labels = build_frame_labels(seqs, ball_5hz(cfg, match_id), meta, cfg)
    stats |= fb_stats | {
        "period_frames": sequences.period_frames(meta).height,
        "label_frames": labels.height,
        "labelled_share": round(float(labels["sequence_id"].is_not_null().mean()), 4),
    }
    return seqs, labels, stats
