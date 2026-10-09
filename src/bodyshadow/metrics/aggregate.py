"""Per-90 aggregation and exposure accounting for xGPpos (phase 5b).

    xGPpos_per90(d) = [ sum_frames dV_d * dt / usable_defensive_s_d ] * defensive_s_per90_d

The body-attributable threat-reduction *rate* per usable defensive second, scaled to a standard 90
minutes of defending. Units: modelled-threat-seconds per 90 — explicitly not goals.

- `dt = 1 / stream.subsample_hz` per 5 Hz frame.
- `usable_defensive_s` counts every defensive frame within the stream radius in which `d` had
  usable pose (`pose_coverage.usable`), **including** frames outside the shooting zone and frames
  the cull settled: being out of the goal cone is exposure, and it contributes `dV = 0`.
- `defensive_s_per90` is `d`'s team's defensive-phase seconds per 90 of `d`'s on-pitch minutes
  (`players.start_s/end_s`, on the match clock that runs on across both periods).
- `covered_share` = usable seconds / all of `d`'s defensive seconds within the radius. Pose follows
  the camera, so covered time is ball-near time — where shot threat lives, but not a random sample.
- Contact frames (ball inside a body, `dV` null) leave the sum, not the exposure.

Ranked only with `value.min_rank_exposure_s` of usable *shooting-zone* exposure (phase00 §6.3).
"""

import polars as pl

from bodyshadow.config import Config
from bodyshadow.io.convert import scan

SECONDS_PER_90 = 90 * 60.0


def frame_clock(meta: pl.DataFrame, tracking_fps: int) -> pl.Expr:
    """Expression: elapsed match seconds of `frame`, continuing across the half-time break."""
    p1s, p1e = meta["p1_start_frame"][0], meta["p1_end_frame"][0]
    p2s = meta["p2_start_frame"][0]
    first_half = (p1e - p1s) / tracking_fps
    f = pl.col("frame")
    return (
        pl.when(f < p2s)
        .then((f - p1s) / tracking_fps)
        .otherwise(first_half + (f - p2s) / tracking_fps)
        .cast(pl.Float32)
    )


def exposure(cfg: Config, match_ids: list[int], coverage: str = "pose_coverage") -> pl.DataFrame:
    """Per `(match_id, player_id)` outfield defender: the exposure columns.

    `coverage` names the derived table holding one row per in-radius defender-frame with a
    `usable` flag: `pose_coverage` (Phase 5, usable pose) or `surrogate_pred` (Phase 6, the covered
    region the surrogate is applied in). Everything else is identical.
    """
    dt = 1.0 / float(cfg.stream.subsample_hz)
    fps = int(cfg.data.tracking_fps)
    out = []
    for mid in match_ids:
        meta = scan(cfg.paths.parquet_root, "match_meta", [mid]).collect()
        players = scan(cfg.paths.parquet_root, "players", [mid]).collect()
        labels = (
            scan(cfg.paths.derived_root, "frame_labels", [mid])
            .filter(pl.col("defending_team_id").is_not_null())
            .select("frame", "defending_team_id", frame_clock(meta, fps).alias("t"))
            .collect()
        )
        end = float(
            labels["t"].max() if labels.height else 0.0
        )  # the last labelled instant closes the match for players with no end time
        on = players.filter(~pl.col("is_gk")).select(
            "player_id", "team_id", "position_group",
            pl.col("start_s").fill_null(0.0).alias("t0"),
            pl.col("end_s").fill_null(end).clip(upper_bound=end).alias("t1"),
        )  # fmt: skip
        team_def = (
            on.join(labels, left_on="team_id", right_on="defending_team_id")
            .filter((pl.col("t") >= pl.col("t0")) & (pl.col("t") < pl.col("t1")))
            .group_by("player_id")
            .agg((pl.len() * dt).alias("team_defensive_s"))
        )
        cover = (
            scan(cfg.paths.derived_root, coverage, [mid])
            .group_by("player_id")
            .agg(
                (pl.col("usable").sum() * dt).alias("usable_defensive_s"),
                (pl.len() * dt).alias("radius_defensive_s"),
            )
            .collect()
        )
        out.append(
            on.join(cover, on="player_id", how="inner")  # defenders the pose stream saw
            .join(team_def, on="player_id", how="left")
            .with_columns(
                pl.lit(mid, pl.Int32).alias("match_id"),
                ((pl.col("t1") - pl.col("t0")) / 60.0).alias("on_pitch_min"),
            )
        )
    df = pl.concat(out).with_columns(
        (pl.col("usable_defensive_s") / pl.col("radius_defensive_s")).alias("covered_share"),
        (
            pl.col("team_defensive_s").fill_null(0.0) / (pl.col("on_pitch_min") * 60.0)
            * SECONDS_PER_90
        ).alias("defensive_s_per90"),
    )  # fmt: skip
    return df.select(
        "match_id", "player_id", "team_id", pl.col("position_group").cast(pl.String),
        pl.col("on_pitch_min").cast(pl.Float32), pl.col("usable_defensive_s").cast(pl.Float32),
        pl.col("radius_defensive_s").cast(pl.Float32), pl.col("covered_share").cast(pl.Float32),
        pl.col("defensive_s_per90").cast(pl.Float32),
    )  # fmt: skip


def per90(delta_v: pl.LazyFrame, exp: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """One row per defender in `exp`: shooting-zone exposure, per-90 xGPpos and its twins, rank."""
    dt = 1.0 / float(cfg.stream.subsample_hz)
    sums = (
        delta_v.group_by("match_id", "player_id")
        .agg(
            (pl.len() * dt).alias("shooting_zone_s"),
            (pl.col("dV").sum() * dt).alias("sum_dV_s"),
            (pl.col("dV_size").sum() * dt).alias("sum_dV_size_s"),
            (pl.col("dV_posture").sum() * dt).alias("sum_dV_posture_s"),
            (pl.col("dOmega_q").sum() * dt).alias("sum_dOmega_q_s"),
            (pl.col("dOmega_sr").sum() * dt).alias("sum_dOmega_sr_s"),
            pl.col("culled").mean().alias("culled_share"),
        )
        .collect()
    )
    df = exp.join(sums, on=["match_id", "player_id"], how="left").with_columns(
        pl.col("shooting_zone_s").fill_null(0.0)
    )
    rate = pl.col("defensive_s_per90") / pl.col("usable_defensive_s")
    df = df.with_columns(
        *(
            (pl.col(f"sum_{name}_s").fill_null(0.0) * rate).cast(pl.Float32).alias(out)
            for name, out in [
                ("dV", "xgppos_per90"),
                ("dV_size", "xgppos_size_per90"),
                ("dV_posture", "xgppos_posture_per90"),
                ("dOmega_q", "domega_q_per90"),
                ("dOmega_sr", "domega_sr_per90"),
            ]
        ),
        (pl.col("shooting_zone_s") >= float(cfg.value.min_rank_exposure_s)).alias("ranked"),
    )
    return rank(df)


def rank(df: pl.DataFrame, value: str = "xgppos_per90") -> pl.DataFrame:
    """`rank` (1 = largest `value`) among ranked players; null for the others."""
    ranked = (
        df.filter(pl.col("ranked"))
        .with_columns(pl.col(value).rank("ordinal", descending=True).cast(pl.Int32).alias("rank"))
        .select("match_id", "player_id", "rank")
    )
    return df.drop("rank", strict=False).join(ranked, on=["match_id", "player_id"], how="left")


def per_possession(delta_v: pl.LazyFrame, cfg: Config, match_ids: list[int]) -> pl.DataFrame:
    """Per `(match_id, player_id, possession_id)`: usable exposure, sum dV dt (phase 7)."""
    dt = 1.0 / float(cfg.stream.subsample_hz)
    labels = scan(cfg.paths.derived_root, "frame_labels", match_ids).select(
        "match_id", "frame", "possession_id"
    )
    usable = (
        scan(cfg.paths.derived_root, "pose_coverage", match_ids)
        .filter(pl.col("usable"))
        .join(labels, on=["match_id", "frame"])
        .group_by("match_id", "player_id", "possession_id")
        .agg((pl.len() * dt).alias("usable_defensive_s"))
    )
    dv = (
        delta_v.join(labels, on=["match_id", "frame"])
        .group_by("match_id", "player_id", "possession_id")
        .agg((pl.len() * dt).alias("shooting_zone_s"), (pl.col("dV").sum() * dt).alias("sum_dV_s"))
    )
    return (
        usable.join(dv, on=["match_id", "player_id", "possession_id"], how="left")
        .with_columns(pl.col("shooting_zone_s", "sum_dV_s").fill_null(0.0))
        .sort("match_id", "player_id", "possession_id")
        .collect()
    )
