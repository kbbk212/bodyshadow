"""Q4 — Completeness: players per frame, detection share (near vs far from the ball), and the
run lengths of undetected spans (tracking) and null-joint spans (pose)."""

from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402

from bodyshadow.io.schemas import BALL_ID  # noqa: E402
from scripts.audit._common import (  # noqa: E402
    AuditAnswer,
    AuditIncomplete,
    Ctx,
    quantiles,
    run,
    write_answer,
)

app = typer.Typer(add_completion=False)
NEAR_M = 20.0


def _runs(df: pl.DataFrame, flag: str, frame: str) -> pl.Series:
    """Lengths (in frames) of consecutive runs where `flag` is False, per player."""
    return (
        df.sort("player_id", frame)
        .with_columns(pl.col(flag).rle_id().over("player_id").alias("_r"))
        .filter(~pl.col(flag))
        .group_by("player_id", "_r")
        .agg(pl.len().alias("n"))["n"]
    )


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        counts = (
            ctx.scan("tracking")
            .group_by("match_id", "frame")
            .agg(pl.len().alias("n"), pl.col("is_detected").fill_null(False).sum().alias("n_det"))
        )
        # denominator = every frame with a period (the ball table has one row per frame), so frames
        # whose player list is empty count as 0 players rather than silently disappearing
        per_frame = (
            ctx.scan("ball").select("match_id", "frame")
            .join(counts, on=["match_id", "frame"], how="left")
            .with_columns(pl.col("n").fill_null(0), pl.col("n_det").fill_null(0))
            .collect()
        )  # fmt: skip
        if per_frame.height == 0:
            raise AuditIncomplete("no converted tracking")
        n_hist = per_frame.group_by("n").len().sort("n")
        ball = ctx.scan("ball").select(
            "match_id", "frame", pl.col("x_cm").alias("bx"), pl.col("y_cm").alias("by")
        )
        near = (
            ctx.scan("tracking")
            .join(ball, on=["match_id", "frame"])
            .with_columns(
                (
                    (
                        (
                            (pl.col("x_cm") - pl.col("bx")).cast(pl.Float32) ** 2
                            + (pl.col("y_cm") - pl.col("by")).cast(pl.Float32) ** 2
                        ).sqrt()
                        / 100
                    )
                    < NEAR_M
                ).alias("near")
            )  # fmt: skip
            .group_by("near")
            .agg(
                pl.col("is_detected").fill_null(False).mean().alias("share_detected"),
                pl.len().alias("n"),
            )
            .collect()
        )
        # undetected runs, one match at a time (memory)
        und_runs, joint_runs = [], []
        for mid in ctx.match_ids:
            t = (
                ctx.scan("tracking", [mid])
                .select("player_id", "frame", pl.col("is_detected").fill_null(False))
                .collect()
            )
            und_runs.append(_runs(t, "is_detected", "frame"))
        for mid in ctx.pose_ids:
            p = (
                ctx.scan("pose_tracking", [mid])
                .filter(pl.col("player_id") != BALL_ID)
                .select("player_id", "pose_frame", "has_joints")
                .collect()
            )
            joint_runs.append(_runs(p, "has_joints", "pose_frame"))
        und = pl.concat(und_runs)
        jr = pl.concat(joint_runs)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, s, fps, title in ((axes[0], und, 10, "undetected spans (tracking)"),
                                  (axes[1], jr, 25, "null-joint spans (pose)")):  # fmt: skip
            secs = s.to_numpy() / fps
            ax.hist(np.clip(secs, 0, 30), bins=60, color="#5b6b7f")
            ax.set_yscale("log")
            ax.set_xlabel("span length (s, clipped at 30)")
            ax.set_title(title)
        fig.tight_layout()
        fig_path = ctx.fig_dir / "gap_lengths.png"
        fig.savefig(fig_path, dpi=120)
        plt.close(fig)

        qs = (0.5, 0.9, 0.99)
        near_d = {
            ("near" if r["near"] else "far"): r["share_detected"]
            for r in near.iter_rows(named=True)
            if r["near"] is not None
        }
        evidence = {
            "players_per_frame_hist": dict(
                zip(n_hist["n"].to_list(), n_hist["len"].to_list(), strict=True)
            ),
            "share_frames_22_rows": float((per_frame["n"] == 22).mean()),
            "share_frames_0_rows": float((per_frame["n"] == 0).mean()),
            "share_frames_22_detected": float((per_frame["n_det"] == 22).mean()),
            "share_detected_near_vs_far": near_d,
            "undetected_span_frames_10fps": quantiles(und, qs),
            "null_joint_span_frames_25fps": quantiles(jr, qs),
        }
        p90 = evidence["null_joint_span_frames_25fps"]["p90"]
        write_answer(
            AuditAnswer(
                question="What fraction of frames have all 22 players tracked? What is the distribution of gap lengths?",
                answer=(
                    f"{evidence['share_frames_22_rows']:.1%} of frames list all 22 players "
                    f"({evidence['share_frames_0_rows']:.1%} list none), "
                    f"{evidence['share_frames_22_detected']:.1%} have all 22 detected; detection "
                    f"{near_d.get('near', float('nan')):.0%} within {NEAR_M:.0f} m of the ball vs "
                    f"{near_d.get('far', float('nan')):.0%} beyond; null-joint spans p50/p90 = "
                    f"{evidence['null_joint_span_frames_25fps']['p50']:.0f}/{p90:.0f} pose frames."
                ),
                evidence=evidence,
                figures=[ctx.rel(fig_path)],
                implication=(
                    "Tracking rows are frequently fewer than 22 and far players are mostly extrapolated: "
                    "2D features must carry is_detected. Joint gaps are long-tailed; pose.max_gap_frames "
                    f"stays small (interpolate only short gaps); the p90 gap is {p90:.0f} frames."
                ),
            ),
            ctx.out_dir,
            "q04",
        )

    run(go)


if __name__ == "__main__":
    app()
