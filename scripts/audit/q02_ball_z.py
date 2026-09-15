"""Q2 — Does the ball have z? How often is it detected at pass releases and shots?"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, quantiles, run, write_answer

app = typer.Typer(add_completion=False)
FLIGHT_FRAMES = 15  # 1.5 s after release at 10 fps


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        ball = ctx.scan("ball").collect()
        if ball.height == 0:
            raise AuditIncomplete("ball table empty — run scripts/convert_match.py")
        z = (pl.col("z_cm").cast(pl.Float32) / 100).alias("z")
        overall = ball.select(
            pl.col("z_cm").is_not_null().mean().alias("share_z_non_null"),
            pl.col("is_detected").fill_null(False).mean().alias("share_detected"),
        ).row(0, named=True)

        ev = ctx.scan("events").filter(pl.col("event_type") == "player_possession").collect()
        passes = ev.filter(pl.col("end_type") == "pass").select(
            "match_id", pl.col("frame_end").alias("frame"), "high_pass"
        )
        shots = ev.filter(pl.col("end_type") == "shot").select(
            "match_id", pl.col("frame_end").alias("frame")
        )
        b = ball.select("match_id", "frame", z, "is_detected")
        at_pass = passes.join(b, on=["match_id", "frame"], how="left")
        at_shot = shots.join(b, on=["match_id", "frame"], how="left")

        # max z over the first 1.5 s of flight, by high_pass label
        flights = (
            passes.with_columns(
                pl.int_ranges(pl.col("frame"), pl.col("frame") + FLIGHT_FRAMES).alias("f")
            )
            .explode("f")
            .join(b.rename({"frame": "f"}), on=["match_id", "f"], how="left")
            .group_by("match_id", "frame", "high_pass")
            .agg(pl.col("z").max().alias("zmax"))
        )
        by_label = {
            str(lbl): quantiles(flights.filter(pl.col("high_pass").eq_missing(lbl))["zmax"])
            for lbl in (True, False, None)
        }
        evidence = {
            "all_frames": overall,
            "at_pass_release": {
                "n": at_pass.height,
                "share_detected": at_pass["is_detected"].fill_null(False).mean(),
                "z_m": quantiles(at_pass["z"]),
            },
            "at_shots": {
                "n": at_shot.height,
                "share_detected": at_shot["is_detected"].fill_null(False).mean(),
                "z_m": quantiles(at_shot["z"]),
            },
            "max_z_first_1_5s_by_high_pass": by_label,
        }
        sep = by_label["True"]["p50"] - by_label["False"]["p50"]
        write_answer(
            AuditAnswer(
                question="Does the ball have a z coordinate? If not, what fallback is needed for ray origins?",
                answer=(
                    f"Yes: z present on {overall['share_z_non_null']:.1%} of frames; ball detected on "
                    f"{evidence['at_pass_release']['share_detected']:.0%} of pass releases and "
                    f"{evidence['at_shots']['share_detected']:.0%} of shots; median max z in flight "
                    f"{by_label['True']['p50']:.2f} m (high_pass) vs {by_label['False']['p50']:.2f} m (ground)."
                ),
                evidence=evidence,
                implication=(
                    "Ray origin = measured ball; fallback only where z is null. "
                    + (
                        "Ball z separates lofted from ground passes, so it can fill null high_pass labels."
                        if sep > 0.5
                        else "Ball z barely separates lofted passes — keep high_pass as the only label."
                    )
                ),
            ),
            ctx.out_dir,
            "q02",
        )

    run(go)


if __name__ == "__main__":
    app()
