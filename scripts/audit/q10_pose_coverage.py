"""Q10 — Pose coverage where the analysis needs it: THE go/no-go number.

"Usable" = every `pose.core_joints` joint present with `p90_mae_cm <= pose.max_joint_err_cm`.
All positions come from the pose file on the aligned 5 Hz grid (pose_frame % 5 == 0), in raw
orientation — lane geometry and distances are orientation-invariant, so no flip is needed here.

- frame level: share of player-frames with joints; share of in-play defending players within
  `stream.defender_radius_m` of the ball that are usable;
- passes: at release (event frame_end rounded down to an even frame), the k=3 defending outfield
  players nearest the ball->receiver lane (along in [0,1], smallest perpendicular distance) ->
  N1/N2/N3 = passes whose first 1/2/3 lane slots are all usable (passes with no lane defender
  count as usable: the body cannot change them);
- shooting zone: usable defender-seconds with the ball within 35 m of the defended goal.
"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.io import raw
from bodyshadow.io.coords import raw_directions
from bodyshadow.io.joints import kp_ids
from bodyshadow.io.schemas import BALL_ID
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, run, write_answer
from scripts.audit.q06_counts import is_restart

app = typer.Typer(add_completion=False)
K = 3
SHOOT_M = 35.0
MIN_EXPOSURE_S = 120.0  # phase00 §6.3, decided 15 Sep (was 600 s: unattainable, max 6.2 min)
DT = 0.2  # aligned grid spacing (s)


def _in_play(frames: pl.DataFrame, phases: pl.DataFrame) -> pl.DataFrame:
    """Attach the phase (team in possession) to each frame, keeping only in-play frames."""
    ph = phases.select("phase_index", "frame_start", "frame_end", "team_in_possession_id").sort(
        "frame_start"
    )
    return (
        frames.sort("frame")
        .join_asof(ph, left_on="frame", right_on="frame_start")
        .filter(pl.col("frame") <= pl.col("frame_end"))
    )


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        cfg = ctx.cfg
        core = kp_ids(list(cfg.pose.core_joints))
        thr_mm = int(cfg.pose.max_joint_err_cm * 10)
        radius_cm = cfg.stream.defender_radius_m * 100
        per_match, pass_tables, exposure_tables = {}, [], []

        for mid in ctx.pose_ids:
            meta = raw.read_match_meta(raw.match_files(ctx.raw_root, mid).match_json)
            dirs = raw_directions(meta)
            half_len_cm = meta["pitch_length"] * 50
            players = ctx.scan("players", [mid]).select("player_id", "team_id", "is_gk").collect()
            phases = ctx.scan("phases", [mid]).collect()

            usable = (
                ctx.scan("pose", [mid])
                .filter(
                    (pl.col("pose_frame") % 5 == 0)
                    & pl.col("kp").is_in(core)
                    & (pl.col("p90_err_mm") <= thr_mm)
                )
                .group_by("pose_frame", "player_id")
                .agg(pl.len().alias("n_ok"))
                .filter(pl.col("n_ok") == len(core))
                .select("pose_frame", "player_id", pl.lit(True).alias("usable"))
                .collect(engine="streaming")
            )
            if usable.height == 0:
                raise AuditIncomplete(f"no usable pose rows for {mid} — converted?")
            pt = (
                ctx.scan("pose_tracking", [mid])
                .filter(pl.col("pose_frame") % 5 == 0)
                .with_columns((pl.col("pose_frame") // 5 * 2).cast(pl.Int32).alias("frame"))
                .collect()
            )
            ball = pt.filter(pl.col("player_id") == BALL_ID).select(
                "frame", "period", pl.col("x_cm").alias("bx"), pl.col("y_cm").alias("by")
            )
            ppl = (
                pt.filter(pl.col("player_id") != BALL_ID)
                .join(players, on="player_id", how="left")
                .join(usable, on=["pose_frame", "player_id"], how="left")
                .with_columns(pl.col("usable").fill_null(False))
                .join(ball.drop("period"), on="frame", how="left")
                .with_columns(
                    (
                        (
                            (pl.col("x_cm") - pl.col("bx")).cast(pl.Float32) ** 2
                            + (pl.col("y_cm") - pl.col("by")).cast(pl.Float32) ** 2
                        ).sqrt()
                    ).alias("d_ball_cm")
                )
            )

            # ---- frame level
            frames = _in_play(ball, phases)
            ip = ppl.join(frames.select("frame", "team_in_possession_id"), on="frame")
            dnear = ip.filter(
                (pl.col("team_id") != pl.col("team_in_possession_id"))
                & ~pl.col("is_gk")
                & (pl.col("d_ball_cm") <= radius_cm)
            )
            frame_level = {
                "player_frames_with_joints_share_all": float(ppl["has_joints"].mean()),
                "in_play_aligned_frames": frames.height,
                "defending_near_ball_player_frames": dnear.height,
                "defending_near_ball_with_joints_share": float(dnear["has_joints"].mean()),
                "defending_near_ball_usable_share": float(dnear["usable"].mean()),
            }

            # ---- passes
            ev = (
                ctx.scan("events", [mid])
                .filter(
                    (pl.col("event_type") == "player_possession") & (pl.col("end_type") == "pass")
                )
                .collect()
            )
            funnel = {"passes": ev.height}
            ev = ev.filter(
                pl.col("pass_outcome").cast(pl.String).is_in(["successful", "unsuccessful"])
            )
            funnel["after_outcome"] = ev.height
            ev = ev.filter(pl.col("player_targeted_id").is_not_null())
            funnel["after_receiver"] = ev.height
            ev = ev.filter(~is_restart())
            funnel["after_restarts"] = ev.height
            ev = ev.filter(~pl.col("fully_extrapolated").fill_null(False))
            funnel["after_fully_extrapolated"] = ev.height
            ps = ev.select(
                "event_id", "team_id", pl.col("player_targeted_id").alias("rcv"),
                (pl.col("pass_outcome").cast(pl.String) == "successful").alias("completed"),
                pl.col("x_start_cm").alias("ev_x"),
                (pl.col("frame_end") - pl.col("frame_end") % 2).cast(pl.Int32).alias("frame"),
            ).join(ball.select("frame", "bx", "by"), on="frame", how="inner")  # fmt: skip
            rcv = ppl.select(
                "frame",
                pl.col("player_id").alias("rcv"),
                pl.col("x_cm").alias("rx"),
                pl.col("y_cm").alias("ry"),
            )
            ps = ps.join(rcv, on=["frame", "rcv"], how="inner")
            funnel["with_ball_and_receiver_position"] = ps.height
            ps = (
                ps.with_columns(
                    (pl.col("rx") - pl.col("bx")).cast(pl.Float32).alias("ux"),
                    (pl.col("ry") - pl.col("by")).cast(pl.Float32).alias("uy"),
                )
                .with_columns((pl.col("ux") ** 2 + pl.col("uy") ** 2).sqrt().alias("len_cm"))
                .filter(pl.col("len_cm") > 100)
            )
            funnel["length_gt_1m"] = ps.height
            defs = ppl.filter(~pl.col("is_gk").fill_null(False)).select(
                "frame",
                pl.col("team_id").alias("dteam"),
                "player_id",
                pl.col("x_cm").alias("dx"),
                pl.col("y_cm").alias("dy"),
                "usable",
                "has_joints",
            )
            lane = (
                ps.join(defs, on="frame")
                .filter(pl.col("dteam") != pl.col("team_id"))
                .with_columns(
                    (
                        (
                            (pl.col("dx") - pl.col("bx")) * pl.col("ux")
                            + (pl.col("dy") - pl.col("by")) * pl.col("uy")
                        )
                        / pl.col("len_cm") ** 2
                    ).alias("along"),
                    (
                        (
                            (
                                (pl.col("dx") - pl.col("bx")) * pl.col("uy")
                                - (pl.col("dy") - pl.col("by")) * pl.col("ux")
                            )
                            / pl.col("len_cm")
                        ).abs()
                    ).alias("perp_cm"),
                )
                .filter(pl.col("along").is_between(0, 1))
                .sort("event_id", "perp_cm")
                .with_columns(pl.int_range(pl.len()).over("event_id").alias("slot"))
                .filter(pl.col("slot") < K)
            )
            slots = lane.group_by("event_id").agg(
                pl.len().alias("n_lane"),
                *[
                    pl.col("usable").filter(pl.col("slot") < k).all().alias(f"ok{k}")
                    for k in (1, 2, 3)
                ],
                pl.col("perp_cm").first().alias("slot1_perp_cm"),
            )
            pt_tab = ps.join(slots, on="event_id", how="left").with_columns(
                pl.col("n_lane").fill_null(0),
                *[pl.col(f"ok{k}").fill_null(True) for k in (1, 2, 3)],
                pl.lit(mid).alias("match_id"),
            )
            pass_tables.append(pt_tab)

            # ---- shooting zone exposure
            fz = (
                frames.join(
                    dirs.rename({"team_id": "team_in_possession_id"}),
                    on=["period", "team_in_possession_id"],
                )
                .with_columns(
                    (
                        (
                            (pl.col("bx") - pl.col("raw_dir") * half_len_cm).cast(pl.Float32) ** 2
                            + pl.col("by").cast(pl.Float32) ** 2
                        ).sqrt()
                        / 100
                    ).alias("d_goal_m")
                )
                .filter(pl.col("d_goal_m") <= SHOOT_M)
            )
            ex = (
                ppl.join(fz.select("frame", "team_in_possession_id"), on="frame")
                .filter(
                    (pl.col("team_id") != pl.col("team_in_possession_id"))
                    & ~pl.col("is_gk")
                    & (pl.col("d_ball_cm") <= radius_cm)
                )
                .group_by("player_id")
                .agg(
                    (pl.len() * DT).alias("exposure_s"),
                    (pl.col("usable").sum() * DT).alias("usable_s"),
                )
                .with_columns(pl.lit(mid).alias("match_id"))
            )
            exposure_tables.append(ex)
            per_match[mid] = {
                "frame_level": frame_level,
                "pass_funnel": funnel,
                "shooting_zone_frames": fz.height,
            }

        passes = pl.concat(pass_tables)
        expo = pl.concat(exposure_tables)
        n = {f"N{k}": int(passes[f"ok{k}"].sum()) for k in (1, 2, 3)}
        comp = {
            f"N{k}_completion": float(passes.filter(pl.col(f"ok{k}"))["completed"].mean())
            for k in (1, 2, 3)
        }
        bias = (
            passes.with_columns(pl.col("ok3").alias("included"))
            .group_by("included")
            .agg(
                pl.len().alias("n"),
                pl.col("completed").mean().alias("completion"),
                (pl.col("len_cm").mean() / 100).alias("mean_length_m"),
                (pl.col("ev_x") > 1750).mean().alias("share_final_third"),
                (pl.col("n_lane") == 0).mean().alias("share_no_lane_defender"),
            )
        )
        n_ranked = int((expo["usable_s"] >= MIN_EXPOSURE_S).sum())
        write_answer(
            AuditAnswer(
                question="Pose coverage where it matters: lane defenders at pass release; defenders in the shooting zone (O1).",
                answer=(
                    f"Of {passes.height:,} eligible passes in the pose matches, N1/N2/N3 = "
                    f"{n['N1']:,}/{n['N2']:,}/{n['N3']:,} have their first 1/2/3 lane defenders usable "
                    f"(completion {comp['N3_completion']:.0%} in N3 vs {passes['completed'].mean():.0%} overall); "
                    f"{n_ranked} defenders have >= {MIN_EXPOSURE_S / 60:.0f} min usable shooting-zone exposure."
                ),
                evidence={
                    "eligible_passes": passes.height,
                    **n,
                    **comp,
                    "overall_completion": float(passes["completed"].mean()),
                    "passes_with_no_lane_defender": int((passes["n_lane"] == 0).sum()),
                    "inclusion_bias_N3": bias.to_dicts(),
                    "shooting_zone": {
                        "defenders_with_exposure": expo.height,
                        "min_exposure_s": MIN_EXPOSURE_S,
                        "defenders_ge_min_usable": n_ranked,
                        "usable_share_of_exposure": float(
                            expo["usable_s"].sum() / expo["exposure_s"].sum()
                        ),
                        "usable_s": {
                            f"p{int(p * 100)}": float(expo["usable_s"].quantile(p))
                            for p in (0.1, 0.5, 0.9)
                        }
                        | {"max": float(expo["usable_s"].max())},
                        "defenders_ge_usable_s": {
                            t: int((expo["usable_s"] >= t).sum()) for t in (60, 120, 180, 300, 600)
                        },
                        "zone_minutes_per_team_match_max": max(
                            v["shooting_zone_frames"] for v in per_match.values()
                        )
                        * DT
                        / 60,
                        "note": "the ball is in either team's shooting zone for only ~11 min per match (both teams); "
                        "the original 10-minute-per-defender threshold was unattainable, so phase00 §6.3 uses 2 min (15 Sep)",
                    },
                    "per_match": per_match,
                    "definitions": {
                        "usable": f"all of {list(cfg.pose.core_joints)} with p90_mae_cm <= {cfg.pose.max_joint_err_cm}",
                        "k": K,
                        "shooting_zone_m": SHOOT_M,
                        "radius_m": cfg.stream.defender_radius_m,
                    },
                },
                implication="Feeds the phase00 §6.3 go/no-go tree (applied in render_report).",
            ),
            ctx.out_dir,
            "q10",
        )

    run(go)


if __name__ == "__main__":
    app()
