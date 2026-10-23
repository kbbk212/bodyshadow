"""Effective reach from the cleaned pose (phase 7f, `docs/phase7f_analysis_plan.md` §1.3).

For every usable defender-frame (Phase 2's `pose_coverage.usable`, 5 Hz) with the ball within
`engage.intercept.reach_ball_dist_m`, the reach sample is the largest **horizontal** distance from
`midHip` to any foot joint. A player's effective reach is a high quantile of those samples; the
population reach (the median over players) is the `reach_m` the 2D interception model uses.
"""

import numpy as np
import polars as pl

from bodyshadow.io.joints import JOINTS

FOOT_JOINTS = ("lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")
HIP = "midHip"


def reach_samples(
    pose: pl.DataFrame, coverage: pl.DataFrame, max_ball_dist_m: float
) -> pl.DataFrame:
    """`frame, player_id, reach_m` per usable defender-frame near the ball.

    `pose` is `pose_clean` (`frame, player_id, kp, x_cm, y_cm`); `coverage` is `pose_coverage`
    (`frame, player_id, usable, dist_ball_m`). Frames missing `midHip` or every foot joint drop.
    """
    hip = JOINTS.index(HIP)
    feet = [JOINTS.index(j) for j in FOOT_JOINTS]
    keep = coverage.filter(pl.col("usable") & (pl.col("dist_ball_m") <= max_ball_dist_m)).select(
        "frame", "player_id"
    )
    p = pose.filter(pl.col("kp").is_in([hip, *feet])).join(keep, on=["frame", "player_id"])
    h = p.filter(pl.col("kp") == hip).select(
        "frame", "player_id", pl.col("x_cm").alias("hx"), pl.col("y_cm").alias("hy")
    )
    f = p.filter(pl.col("kp") != hip).join(h, on=["frame", "player_id"], how="inner")
    dist = (
        (pl.col("x_cm").cast(pl.Float32) - pl.col("hx")) ** 2
        + (pl.col("y_cm").cast(pl.Float32) - pl.col("hy")) ** 2
    ).sqrt() / 100.0
    return (
        f.group_by("frame", "player_id")
        .agg(dist.max().cast(pl.Float32).alias("reach_m"))
        .sort("frame", "player_id")
    )


def effective_reach(samples: pl.DataFrame, q: float, min_frames: int) -> pl.DataFrame:
    """Per player: the `q` quantile of the reach samples (players with >= `min_frames`)."""
    return (
        samples.group_by("player_id")
        .agg(pl.len().alias("frames"), pl.col("reach_m").quantile(q).alias("reach_m"))
        .filter(pl.col("frames") >= min_frames)
        .sort("player_id")
    )


def population_reach(per_player: pl.DataFrame) -> float:
    return float(np.median(per_player["reach_m"].to_numpy())) if per_player.height else float("nan")
