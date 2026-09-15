"""Q3 — Tracking rate, overlap with pose matches, and pose-file vs tracking-file agreement.

At aligned instants (`pose_frame = 2.5 * frame`, even tracking frames) compare player (x, y), ball
(x, y, z) and `is_detected` between the two files, and search small pose-frame offsets for the one
that minimises the disagreement (the exact frame mapping).
"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.io.schemas import BALL_ID
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, quantiles, run, write_answer

app = typer.Typer(add_completion=False)
SAMPLE_EVERY = 20  # tracking frames (2 s)
OFFSETS = range(-3, 4)  # pose frames


def _xy(lf: pl.LazyFrame, prefix: str) -> pl.LazyFrame:
    return lf.select(
        "frame", "player_id",
        (pl.col("x_cm").cast(pl.Float32) / 100).alias(f"{prefix}x"),
        (pl.col("y_cm").cast(pl.Float32) / 100).alias(f"{prefix}y"),
        pl.col("is_detected").alias(f"{prefix}det"),
    )  # fmt: skip


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        frames = ctx.scan("ball").select("match_id", "frame", "t_s", "period").collect()
        if frames.height == 0:
            raise AuditIncomplete("no converted tracking")
        steps = (
            frames.sort("match_id", "frame")
            .group_by("match_id")
            .agg(
                pl.col("t_s").diff().drop_nulls().median().alias("dt"),
            )
        )
        rate = 1 / float(steps["dt"].median())
        tracked = sorted(frames["match_id"].unique().to_list())
        per_match = {}
        for mid in ctx.pose_ids:
            if mid not in tracked:
                raise AuditIncomplete(f"pose match {mid} has no tracking")
            trk = _xy(
                ctx.scan("tracking", [mid]).filter(pl.col("frame") % SAMPLE_EVERY == 0), "t_"
            ).collect()
            ball_t = (
                ctx.scan("ball", [mid]).filter(pl.col("frame") % SAMPLE_EVERY == 0)
                .select("frame", *[(pl.col(f"{a}_cm").cast(pl.Float32) / 100).alias(f"t_b{a}") for a in "xyz"])
                .collect()
            )  # fmt: skip
            offs = {}
            for off in OFFSETS:
                pt = (
                    ctx.scan("pose_tracking", [mid])
                    .with_columns(((pl.col("pose_frame") - off) * 2 / 5).alias("fr"))
                    .filter((pl.col("fr") % SAMPLE_EVERY == 0) & (pl.col("fr") == pl.col("fr").round()))
                    .with_columns(pl.col("fr").cast(pl.Int32).alias("frame"))
                )  # fmt: skip
                pp = _xy(pt.filter(pl.col("player_id") != BALL_ID), "p_").collect()
                j = trk.join(pp, on=["frame", "player_id"])
                d = ((j["t_x"] - j["p_x"]) ** 2 + (j["t_y"] - j["p_y"]) ** 2).sqrt()
                pb = (
                    pt.filter(pl.col("player_id") == BALL_ID)
                    .select("frame", *[(pl.col(f"{a}_cm").cast(pl.Float32) / 100).alias(f"p_b{a}") for a in "xyz"])
                    .collect()
                )  # fmt: skip
                jb = ball_t.join(pb, on="frame")
                db = sum((jb[f"t_b{a}"] - jb[f"p_b{a}"]) ** 2 for a in "xy").sqrt()
                dz = (jb["t_bz"] - jb["p_bz"]).abs()
                both_det = j.filter(pl.col("t_det").is_not_null() & pl.col("p_det").is_not_null())
                offs[off] = {
                    "n_player_pairs": j.height,
                    "player_xy_m": quantiles(d),
                    "ball_xy_m": quantiles(db),
                    "ball_z_abs_m": quantiles(dz),
                    "is_detected_agreement": float((both_det["t_det"] == both_det["p_det"]).mean())
                    if both_det.height
                    else None,
                }
            best = min(offs, key=lambda o: offs[o]["player_xy_m"]["p50"])
            per_match[mid] = {"best_pose_frame_offset": best, "by_offset": offs}
        best_all = [v["best_pose_frame_offset"] for v in per_match.values()]
        m0 = per_match[ctx.pose_ids[0]]["by_offset"][best_all[0]]
        write_answer(
            AuditAnswer(
                question="How many matches have XY tracking, at what rate? Overlap with pose matches? Pose-file vs tracking-file agreement at aligned frames?",
                answer=(
                    f"{len(tracked)} matches at {rate:.1f} fps; both pose matches included. At aligned "
                    f"frames (best pose offset {best_all}), player xy differs by median "
                    f"{m0['player_xy_m']['p50']:.3f} m (p95 {m0['player_xy_m']['p95']:.2f} m), ball xy by "
                    f"{m0['ball_xy_m']['p50']:.3f} m; is_detected agrees on {m0['is_detected_agreement']:.1%}."
                ),
                evidence={
                    "tracking_fps": rate,
                    "tracking_matches": tracked,
                    "per_pose_match": per_match,
                },
                implication=(
                    "pose_frame = 2.5 x frame holds with offset "
                    f"{best_all}; the pose file is used as the 25 fps geometry source for pose matches "
                    "(joints, players and ball from one consistent file); tracking files feed 2D features."
                ),
            ),
            ctx.out_dir,
            "q03",
        )

    run(go)


if __name__ == "__main__":
    app()
