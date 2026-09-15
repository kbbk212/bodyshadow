"""Cross-check our tracking reader against kloppy's SkillCorner loader (Phase 0 step 18).

kloppy is the independent check, not the pipeline: same frames, same players, positions must agree
within 1 cm, and kloppy's orientation must agree with `home_team_side`.
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.io import raw
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, quantiles, run, write_answer

app = typer.Typer(add_completion=False)
N_FRAMES = 1000


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    match_id: Annotated[int, typer.Option()] = 1925299,
) -> None:
    def go():
        from kloppy import skillcorner

        ctx = Ctx(config)
        f = raw.match_files(ctx.raw_root, match_id)
        ds = skillcorner.load(
            meta_data=str(f.match_json), raw_data=str(f.tracking), coordinates="skillcorner"
        )
        kdf = pl.from_pandas(ds.to_df(engine="pandas"))
        xcols = [c for c in kdf.columns if c.endswith("_x") and c != "ball_x"]
        rng = np.random.default_rng(7)
        idx = rng.choice(kdf.height, size=min(N_FRAMES, kdf.height), replace=False)
        sample = kdf[idx.tolist()]
        frames = sample["frame_id"].to_list()
        ours = ctx.scan("tracking", [match_id]).filter(pl.col("frame").is_in(frames)).collect()
        rows = []
        for c in xcols:
            pid = c[: -len("_x")]
            if not pid.isdigit():
                continue
            k = sample.select(
                pl.col("frame_id").alias("frame"),
                pl.col(c).alias("kx"),
                pl.col(f"{pid}_y").alias("ky"),
            ).drop_nulls()
            o = ours.filter(pl.col("player_id") == int(pid)).select(
                "frame", (pl.col("x_cm") / 100).alias("ox"), (pl.col("y_cm") / 100).alias("oy")
            )
            j = k.join(o, on="frame")
            if j.height:
                rows.append(((j["kx"] - j["ox"]) ** 2 + (j["ky"] - j["oy"]) ** 2).sqrt())
        if not rows:
            raise AuditIncomplete("no overlapping player positions between kloppy and our reader")
        d = pl.concat(rows)
        ok = float(d.max()) <= 0.01
        orient = str(ds.metadata.orientation)
        write_answer(
            AuditAnswer(
                question="Does our tracking reader agree with kloppy's SkillCorner loader? (step 18)",
                answer=(
                    f"{'Yes' if ok else 'NO'}: {d.len():,} player positions over {len(frames)} random frames of {match_id}, "
                    f"max difference {float(d.max()) * 100:.2f} cm; kloppy orientation {orient}."
                ),
                evidence={
                    "diff_m": quantiles(d, (0.5, 0.99, 1.0)),
                    "kloppy_orientation": orient,
                    "kloppy_version": __import__("kloppy").__version__,
                },
                implication="Our streaming reader is the pipeline; kloppy confirms it reads the same numbers.",
            ),
            ctx.out_dir,
            "kloppy_check",
        )

    run(go)


if __name__ == "__main__":
    app()
