"""Close-range moments and real body positions on the pose matches (phase 7k).

    uv run python -m scripts.build_closeups --config configs/paths.yaml [--force]

For each pose match and each variant (`3m` primary; `2m`, `4m`, `engagement`, `3m_settle` arms): the
moments (`shadow/closeups.py`), the defender's body position (`pose/posture.py`), the carrier's
progress, the negative-control progress before the moment, covariates from tracking, and the placebo
teammate's body. Writes `closeups` (one file per match) and, for the gate, the frame-to-frame
changes of each measure on still frames to `outputs/phase7k/still/`. Needs `clean_pose`,
`compute_occlusion`, `build_surrogate_features`, `build_engagements`.
"""

import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io import coords
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import JOINTS
from bodyshadow.io.schemas import Closeups
from bodyshadow.pose import posture
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import closeups, engage

app = typer.Typer(add_completion=False)
STAGE = "closeups"
SECTIONS = ("data", "stream", "pose", "surrogate", "engage", "posture")
FEAT_COLS = (
    "frame",
    "player_id",
    "team_id",
    "x_m",
    "y_m",
    "ball_x_m",
    "ball_y_m",
    "speed",
    "closing_speed_ball",
    "n_def_between_ball_goal",
    "is_detected",
    "phase_type",
)
PLACEBO = ("p2", "p3", "p7")


class MatchData:
    """Everything one pose match needs, loaded once."""

    def __init__(self, cfg: Config, mid: int):
        pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
        self.mid, self.cfg = mid, cfg
        self.step = int(cfg.data.tracking_fps) // int(cfg.stream.subsample_hz)
        self.events = scan(pq, "events", [mid]).collect()
        self.roster = (
            scan(pq, "players", [mid])
            .select("player_id", "team_id", "is_gk", pl.col("position_group").cast(pl.String))
            .collect()
        )
        self.meta = scan(pq, "match_meta", [mid]).collect()
        self.dirs = coords.raw_directions_from_table(self.meta)
        self.track = (
            scan(pq, "tracking", [mid])
            .select("period", "frame", "player_id", "x_cm", "y_cm", "is_detected")
            .collect()
        )
        self.labels = scan(root, "frame_labels", [mid]).collect()
        self.idx = engage.label_index(self.labels, self.step)
        self.feats = scan(root, "surrogate_features", [mid]).select(FEAT_COLS).collect()
        self.cov = (
            scan(root, "pose_coverage", [mid])
            .select("frame", "player_id", "usable", "attack_sign")
            .collect()
        )
        ids = [JOINTS.index(n) for n in posture.JOINT_NAMES]
        pose = (
            scan(root, "pose_clean", [mid])
            .filter(pl.col("kp").is_in(ids))
            .select("frame", "player_id", "kp", "x_cm", "y_cm", "z_cm")
            .collect()
        )
        self.wide = posture.wide_joints(pose)
        del pose
        self.leg = posture.leg_lengths(scan(root, "player_bone_medians", [mid]).collect())
        self.face = (
            scan(root, "occlusion", [mid])
            .select(
                "frame",
                "player_id",
                pl.col("facing_cos").alias("fc"),
                pl.col("facing_sin").alias("fs"),
            )
            .collect()
        )
        self.pose_track = (
            scan(pq, "pose_tracking", [mid])
            .select(
                (pl.col("pose_frame") * 2 // 5).cast(pl.Int32).alias("frame"),
                "pose_frame",
                pl.col("player_id").alias("carrier_id"),
                pl.col("x_cm").alias("px"),
                pl.col("y_cm").alias("py"),
            )
            .filter(pl.col("pose_frame") % 5 == 0)
            .drop("pose_frame")
            .collect()
        )
        shots = self.events.filter(pl.col("end_type").cast(pl.String) == "shot")
        self.shots = shots.select(pl.col("frame_end").alias("frame"), "team_id")


def body_at(md: MatchData, targets: pl.DataFrame) -> pl.DataFrame:
    """`p1..p7, knee` for `targets` (`key, body_frame, player_id, carrier_id`), to the carrier."""
    t = (
        targets.join(
            md.cov, left_on=["body_frame", "player_id"], right_on=["frame", "player_id"], how="left"
        )
        .join(
            md.pose_track,
            left_on=["body_frame", "carrier_id"],
            right_on=["frame", "carrier_id"],
            how="left",
        )
        .with_columns(
            (pl.col("px").cast(pl.Float32) * pl.col("attack_sign") / 100.0).alias("tx"),
            (pl.col("py").cast(pl.Float32) * pl.col("attack_sign") / 100.0).alias("ty"),
        )
        .join(
            md.wide,
            left_on=["body_frame", "player_id"],
            right_on=["frame", "player_id"],
            how="left",
        )
        .join(md.leg, on="player_id", how="left")
        .join(
            md.face,
            left_on=["body_frame", "player_id"],
            right_on=["frame", "player_id"],
            how="left",
        )
    )
    return posture.body_measures(t).select(
        "key", pl.col("usable").fill_null(False), *posture.MEASURES, "knee"
    )


def assemble(md: MatchData, moments: pl.DataFrame, variant: str, body_offset: int) -> pl.DataFrame:
    cfg, e, po = md.cfg, md.cfg.engage, md.cfg.posture
    m = moments.with_columns(
        (pl.col("frame").cast(pl.String) + "_" + pl.col("player_id").cast(pl.String)).alias("key"),
        (pl.col("frame") + body_offset).cast(pl.Int32).alias("body_frame"),
    )
    frames = m["frame"].to_numpy()
    teams = m["attacking_team_id"].to_numpy()
    p = md.idx.pos(frames)
    lab = np.where(p >= 0, md.idx.team[np.maximum(p, 0)], -1)
    prog, trunc = engage.ball_progress(md.idx, frames, teams, float(e.horizon_s), cfg)
    other = m.join(
        md.roster.select("player_id", pl.col("team_id").alias("def_team")),
        on="player_id",
        how="left",
    )
    lost = engage.lost_within(
        md.idx, frames, other["def_team"].fill_null(-2).to_numpy(), e.lost_window_s, cfg
    )
    window = int(round(float(po.shot_window_s) * int(cfg.data.tracking_fps)))
    m = m.with_columns(
        pl.Series("label_ok", lab == teams),
        pl.Series("possession_id", np.where(p >= 0, md.idx.possession[np.maximum(p, 0)], -1)).cast(
            pl.Int32
        ),
        pl.Series("progress_m", prog.astype(np.float32)).fill_nan(None),
        pl.Series("progress_truncated", trunc),
        pl.Series(
            "progress_before_m",
            closeups.progress_before(md.idx, frames, teams, float(po.before_window_s), cfg).astype(
                np.float32
            ),
        ).fill_nan(None),
        pl.Series("lost_3s", lost),
        pl.Series("shot_10s", closeups.shot_within(frames, teams, md.shots, window)),
    )
    units = m.select(
        pl.col("key").alias("event_id"),
        "frame",
        "carrier_id",
        pl.col("attacking_team_id").alias("carrier_team_id"),
    )
    carriers = md.track.filter(pl.col("player_id").is_in(m["carrier_id"].unique().implode()))
    car = engage.carrier_state(carriers, units, md.dirs, cfg).rename({"event_id": "key"})
    m = m.join(car, on="key", how="left")
    half_len = 0.5 * float(md.meta["pitch_length_m"][0])

    def d_goal(x: str, y: str) -> pl.Expr:
        return ((pl.col(x) - half_len) ** 2 + pl.col(y) ** 2).sqrt()

    f = md.feats.select(
        "frame",
        "player_id",
        "team_id",
        pl.col("x_m").alias("ex"),
        pl.col("y_m").alias("ey"),
        pl.col("speed").alias("defender_speed"),
        pl.col("closing_speed_ball").alias("closing_speed"),
        pl.col("n_def_between_ball_goal").alias("n_def_between"),
        "is_detected",
        pl.col("phase_type").cast(pl.String).fill_null("fallback").alias("phase_type"),
        pl.lit(True).alias("has_feats"),
    )
    m = m.join(f, on=["frame", "player_id"], how="left").with_columns(
        ((pl.col("ex") - pl.col("carrier_x_m")) ** 2 + (pl.col("ey") - pl.col("carrier_y_m")) ** 2)
        .sqrt()
        .alias("dist_carrier_m"),
        (d_goal("ex", "ey") < d_goal("carrier_x_m", "carrier_y_m")).alias("goal_side"),
    )
    # the carrier's x over the previous 0.4 s, on the same normalisation (arm)
    k = int(round(float(po.settle_offset_s) * int(cfg.data.tracking_fps)))
    past = md.track.select(
        (pl.col("frame") + k).cast(pl.Int32).alias("frame"),
        pl.col("player_id").alias("carrier_id"),
        pl.col("x_cm").alias("x_past"),
    )
    now = md.track.select(
        "frame", pl.col("player_id").alias("carrier_id"), pl.col("x_cm").alias("x_now")
    )
    sgn = md.dirs.rename({"team_id": "attacking_team_id"})
    m = (
        m.join(past, on=["frame", "carrier_id"], how="left")
        .join(now, on=["frame", "carrier_id"], how="left")
        .join(sgn, on=["period", "attacking_team_id"], how="left")
        .with_columns(
            (
                (
                    (pl.col("x_now") - pl.col("x_past")).cast(pl.Float32)
                    * pl.col("raw_dir").cast(pl.Float32)
                )
                > 0
            ).alias("carrier_advancing")
        )
    )
    body = body_at(md, m.select("key", "body_frame", "player_id", "carrier_id"))
    m = m.join(body, on="key", how="left")

    # placebo: the nearest detected, usable teammate at least placebo_min_dist_m from the carrier
    pool = (
        md.feats.filter(pl.col("is_detected").fill_null(False))
        .select(
            "frame",
            pl.col("player_id").alias("placebo_id"),
            "team_id",
            pl.col("x_m").alias("qx"),
            pl.col("y_m").alias("qy"),
        )
        .join(
            md.cov.filter(pl.col("usable")).select(
                "frame", pl.col("player_id").alias("placebo_id")
            ),
            on=["frame", "placebo_id"],
        )
    )
    cand = (
        m.select(
            "key",
            "frame",
            "player_id",
            "body_frame",
            "carrier_id",
            "team_id",
            "carrier_x_m",
            "carrier_y_m",
        )
        .join(pool, on=["frame", "team_id"], how="inner")
        .filter(pl.col("placebo_id") != pl.col("player_id"))
        .with_columns(
            (
                (pl.col("qx") - pl.col("carrier_x_m")) ** 2
                + (pl.col("qy") - pl.col("carrier_y_m")) ** 2
            )
            .sqrt()
            .alias("placebo_dist_m")
        )
        .filter(pl.col("placebo_dist_m") >= float(po.placebo_min_dist_m))
        .sort("placebo_dist_m")
        .group_by("key", maintain_order=True)
        .first()
    )
    pb = body_at(
        md, cand.select("key", "body_frame", pl.col("placebo_id").alias("player_id"), "carrier_id")
    ).select("key", *[pl.col(c).alias(f"placebo_{c}") for c in PLACEBO])
    m = m.join(cand.select("key", "placebo_id", "placebo_dist_m"), on="key", how="left").join(
        pb, on="key", how="left"
    )

    covariates = [
        "dist_carrier_m",
        "goal_side",
        "carrier_speed",
        "closing_speed",
        "n_def_between",
        "defender_speed",
        "carrier_x_m",
        "carrier_y_m",
        "phase_type",
    ]
    drop = pl.lit(None, pl.String)
    for reason, ok in (
        ("covariate", pl.all_horizontal(pl.col(covariates).is_not_null())),
        ("no_outcome", pl.col("progress_m").is_not_null()),
        ("unusable", pl.col("usable").fill_null(False)),
        ("undetected", pl.col("is_detected").fill_null(False)),
        ("no_features", pl.col("has_feats").fill_null(False)),
        ("label_mismatch", pl.col("label_ok")),
    ):  # the last assignment wins, so the earliest rule in the plan's order is the one recorded
        drop = pl.when(~ok).then(pl.lit(reason)).otherwise(drop)
    groups = md.roster.select("player_id", "position_group")
    return (
        m.with_columns(drop.alias("drop_reason"))
        .join(groups, on="player_id", how="left")
        .with_columns(
            pl.lit(md.mid, pl.Int32).alias("match_id"),
            pl.lit(variant).cast(pl.Categorical).alias("variant"),
            pl.col("drop_reason").cast(pl.Categorical),
            pl.col("phase_type").cast(pl.Categorical),
            pl.col("position_group").cast(pl.Categorical),
            pl.col("n_def_between").cast(pl.Int8),
            pl.col("team_id").cast(pl.Int32),
            pl.col(
                "dist_carrier_m",
                "carrier_x_m",
                "carrier_y_m",
                "carrier_speed",
                "closing_speed",
                "defender_speed",
                "placebo_dist_m",
            ).cast(pl.Float32),
            pl.col("placebo_id").cast(pl.Int32),
        )
        .select(list(Closeups.to_schema().columns))
    )


def engagement_moments(md: MatchData, cfg: Config) -> pl.DataFrame:
    """Kept primary-subtype engagements at their first 5 Hz frame within `close_m` in the event."""
    root = cfg.paths.derived_root
    eng = (
        scan(root, "engagements", [md.mid])
        .filter(
            pl.col("drop_reason").is_null()
            & pl.col("subtype").cast(pl.String).is_in(list(cfg.engage.subtypes))
        )
        .select("event_id", "frame", "player_id", "carrier_id", "period")
        .collect()
    )
    ends = md.events.select("event_id", "frame_end")
    teams = md.roster.select(
        pl.col("player_id").alias("carrier_id"), pl.col("team_id").alias("attacking_team_id")
    )
    five = md.track.filter(pl.col("frame") % md.step == 0).drop_nulls(["x_cm", "y_cm"])
    r = (
        eng.join(ends, on="event_id")
        .join(teams, on="carrier_id")
        .with_columns(
            pl.int_ranges(pl.col("frame"), pl.col("frame_end") + 1, md.step, dtype=pl.Int32).alias(
                "f"
            )
        )
        .explode("f", empty_as_null=True)
        .drop_nulls("f")
        .join(
            five.select(pl.col("frame").alias("f"), "player_id", "x_cm", "y_cm"),
            on=["f", "player_id"],
        )
        .join(
            five.select(
                pl.col("frame").alias("f"),
                pl.col("player_id").alias("carrier_id"),
                pl.col("x_cm").alias("cx"),
                pl.col("y_cm").alias("cy"),
            ),
            on=["f", "carrier_id"],
        )
    )
    d = (
        (pl.col("x_cm") - pl.col("cx")).cast(pl.Float32) ** 2
        + (pl.col("y_cm") - pl.col("cy")).cast(pl.Float32) ** 2
    ).sqrt() / 100.0
    return (
        r.filter(d <= float(cfg.posture.close_m))
        .sort("f")
        .group_by("event_id", maintain_order=True)
        .first()
        .select(
            pl.col("f").alias("frame"),
            "player_id",
            "carrier_id",
            "attacking_team_id",
            pl.col("period").cast(pl.Int8),
        )
        .unique(["frame", "player_id"])
        .sort("frame", "player_id")
    )


def still_rows(md: MatchData, cfg: Config) -> pl.DataFrame:
    """The gate's noise: frame-to-frame changes of each measure while still, toward the ball."""
    d = (
        md.feats.select(
            "frame",
            "player_id",
            "speed",
            pl.col("ball_x_m").alias("tx"),
            pl.col("ball_y_m").alias("ty"),
        )
        .filter(pl.col("speed") < float(cfg.posture.still_speed_mps))
        .join(md.cov.select("frame", "player_id", "usable"), on=["frame", "player_id"])
        .join(md.wide, on=["frame", "player_id"])
        .join(md.leg, on="player_id", how="left")
        .join(md.face, on=["frame", "player_id"], how="left")
    )
    return posture.still_changes(
        posture.body_measures(d), float(cfg.posture.still_speed_mps), md.step
    )


def build_match(cfg: Config, mid: int) -> dict:
    po = cfg.posture
    md = MatchData(cfg, mid)
    poss = closeups.possession_frames(md.events, md.step)
    five = md.track.filter(pl.col("frame") % md.step == 0)
    gap = int(round(float(po.gap_s) * int(cfg.data.tracking_fps)))
    settle = int(round(float(po.settle_offset_s) * int(cfg.data.tracking_fps)))
    roster = md.roster.select("player_id", "team_id", "is_gk")
    primary = closeups.close_moments(poss, five, roster, float(po.close_m), gap)
    parts = [assemble(md, primary, "3m", 0), assemble(md, primary, "3m_settle", settle)]
    for arm in po.close_arms_m:
        moments = closeups.close_moments(poss, five, roster, float(arm), gap)
        parts.append(assemble(md, moments, f"{arm:g}m", 0))
    parts.append(assemble(md, engagement_moments(md, cfg), "engagement", 0))
    df = pl.concat(parts, how="vertical").sort("variant", "frame", "player_id")
    root = cfg.paths.derived_root
    ck.write_chunk(df, ck.match_path(root, STAGE, mid), Closeups)
    still = cfg.paths.outputs_root / "phase7k" / "still"
    still.mkdir(parents=True, exist_ok=True)
    still_rows(md, cfg).write_parquet(still / f"match_id={mid}.parquet")
    p = df.filter(pl.col("variant").cast(pl.String) == "3m")
    return {
        "match_id": mid,
        "moments": p.height,
        "kept": int(p["drop_reason"].is_null().sum()),
        "drops": {
            str(k): int(v)
            for k, v in p.group_by("drop_reason").len().drop_nulls("drop_reason").iter_rows()
        },
    }


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    total = 0
    for mid in cfg.data.pose_match_ids:
        if ck.chunk_done(ck.match_path(root, STAGE, mid)):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"closeups {mid}")
        t0 = time.perf_counter()
        s = build_match(cfg, int(mid))
        total += s["moments"]
        log_stage(
            log_dir, "build_closeups", "match", seconds=round(time.perf_counter() - t0, 1), **s
        )
    ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
