"""Q8 — Per-joint quality: `p90_mae_cm` by joint, by distance to the ball, by detection status.

Runs on the 5 Hz aligned frames (every 5th pose frame) to stay memory-light.
"""

from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402

from bodyshadow.io.joints import JOINTS, kp_ids  # noqa: E402
from bodyshadow.io.schemas import BALL_ID  # noqa: E402
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, run, write_answer  # noqa: E402

app = typer.Typer(add_completion=False)
THRESH_CM = (15, 20, 25, 30)
DIST_BINS = [0, 5, 10, 20, 30, 200]


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        core = kp_ids(list(ctx.cfg.pose.core_joints))
        pose = ctx.scan("pose", ctx.pose_ids).filter(pl.col("pose_frame") % 5 == 0)
        err_cm = pl.col("p90_err_mm").cast(pl.Float32) / 10
        per_joint = (
            pose.group_by("kp")
            .agg(
                pl.len().alias("n"),
                err_cm.quantile(0.05).alias("p5"),
                err_cm.median().alias("p50"),
                err_cm.quantile(0.95).alias("p95"),
            )
            .sort("kp")
            .collect(engine="streaming")
            .with_columns(
                pl.col("kp")
                .replace_strict(dict(enumerate(JOINTS)), return_dtype=pl.String)
                .alias("joint")
            )
        )
        if per_joint.height == 0:
            raise AuditIncomplete("pose table empty — run scripts/convert_match.py")
        core_obs = (
            pose.filter(pl.col("kp").is_in(core))
            .select(err_cm.alias("e"))
            .collect(engine="streaming")["e"]
        )
        shares = {f"<= {t} cm": float((core_obs <= t).mean()) for t in THRESH_CM}

        ptrk = ctx.scan("pose_tracking", ctx.pose_ids).filter(pl.col("pose_frame") % 5 == 0)
        ball = ptrk.filter(pl.col("player_id") == BALL_ID).select(
            "match_id", "pose_frame", pl.col("x_cm").alias("bx"), pl.col("y_cm").alias("by")
        )
        players = (
            ptrk.filter(pl.col("player_id") != BALL_ID)
            .join(ball, on=["match_id", "pose_frame"])
            .with_columns(
                (
                    (
                        ((pl.col("x_cm") - pl.col("bx")).cast(pl.Float32)) ** 2
                        + ((pl.col("y_cm") - pl.col("by")).cast(pl.Float32)) ** 2
                    ).sqrt()
                    / 100
                ).alias("d_ball")
            )
            .select("match_id", "pose_frame", "player_id", "d_ball", "is_detected")
        )
        per_pf = (
            pose.filter(pl.col("kp").is_in(core))
            .group_by("match_id", "pose_frame", "player_id")
            .agg(err_cm.max().alias("core_max_err"))
            .join(players, on=["match_id", "pose_frame", "player_id"])
            .with_columns(pl.col("d_ball").cut(DIST_BINS).alias("dist_bin"))
            .collect(engine="streaming")
        )
        by_dist = (
            per_pf.group_by("dist_bin")
            .agg(
                pl.len().alias("n"), pl.col("core_max_err").median().alias("median_core_max_err_cm")
            )
            .sort("dist_bin")
        )
        by_det = per_pf.group_by("is_detected").agg(
            pl.len().alias("n"), pl.col("core_max_err").median().alias("median_core_max_err_cm")
        )
        thr = float(ctx.cfg.pose.max_joint_err_cm)
        usable_share = float((per_pf["core_max_err"] <= thr).mean())

        fig, ax = plt.subplots(figsize=(10, 4))
        pj = per_joint.sort("p50")
        ax.barh(pj["joint"], pj["p50"], color="#5b6b7f", label="median")
        ax.errorbar(
            pj["p50"],
            range(pj.height),
            xerr=[pj["p50"] - pj["p5"], pj["p95"] - pj["p50"]],
            fmt="none",
            ecolor="#222",
            lw=0.8,
            label="p5–p95",
        )
        ax.axvline(thr, color="#c0392b", ls="--", lw=1, label=f"threshold {thr:.0f} cm")
        ax.set_xlabel("p90_mae_cm (provider error radius)")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig_path = ctx.fig_dir / "joint_error.png"
        fig.savefig(fig_path, dpi=120)
        plt.close(fig)

        write_answer(
            AuditAnswer(
                question="Per-keypoint confidence scores available? Distribution?",
                answer=(
                    f"No confidence score; a per-joint error radius p90_mae_cm. Core-joint observations "
                    f"<= 15/20/25/30 cm: {', '.join(f'{v:.0%}' for v in shares.values())}; with all core joints "
                    f"<= {thr:.0f} cm, {usable_share:.0%} of joint-bearing player-frames are usable."
                ),
                evidence={
                    "per_joint_cm": per_joint.select("joint", "n", "p5", "p50", "p95").to_dicts(),
                    "core_share_below": shares,
                    "core_max_err_by_distance_to_ball": by_dist.with_columns(
                        pl.col("dist_bin").cast(pl.String)
                    ).to_dicts(),
                    "core_max_err_by_is_detected": by_det.to_dicts(),
                    "usable_share_at_threshold": usable_share,
                    "threshold_cm": thr,
                },
                figures=[ctx.rel(fig_path)],
                implication=f"pose.max_joint_err_cm = {thr:.0f} keeps {usable_share:.0%} of joint-bearing player-frames; error is a Phase 5b jitter axis.",
            ),
            ctx.out_dir,
            "q08",
        )

    run(go)


if __name__ == "__main__":
    app()
