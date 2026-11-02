"""The danger surfaces (phase 7i): where shots come from, one fit per held-out match.

    uv run python -m scripts.build_danger_surface --config configs/paths.yaml

For the primary window and each arm's window: `outputs/phase7i/danger_<window>s.npz` (`space/danger.py`).
Needs `build_sequences`.
"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.runtime.logging import log_stage
from bodyshadow.space import danger
from scripts.build_cover_shadow import all_match_ids

app = typer.Typer(add_completion=False)


def surface_path(cfg: Config, window_s: float) -> Path:
    return cfg.paths.outputs_root / "phase7i" / f"danger_{window_s:g}s.npz"


def match_shots(cfg: Config, match_id: int) -> pl.DataFrame:
    """`frame, possession_id` of each shot, through the shot event's phase."""
    ev = (
        scan(cfg.paths.parquet_root, "events", [match_id])
        .filter(pl.col("end_type").cast(pl.String) == "shot")
        .select(pl.col("frame_end").alias("frame"), "phase_index")
        .collect()
    )
    seq = (
        scan(cfg.paths.derived_root, "sequences", [match_id])
        .select(pl.col("sequence_id").alias("phase_index"), "possession_id")
        .collect()
    )
    return ev.join(seq, on="phase_index", how="inner").select("frame", "possession_id")


def targets(cfg: Config, match_id: int, window_s: float, hz: int) -> pl.DataFrame:
    labels = (
        scan(cfg.paths.derived_root, "frame_labels", [match_id])
        .filter(danger.thinned(pl.col("frame"), hz))
        .collect()
    )
    window = int(round(window_s * int(cfg.data.tracking_fps)))
    return danger.shot_targets(labels, match_shots(cfg, match_id), window)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    d = cfg.space.danger
    for w in [float(d["window_s"]), *[float(x) for x in d["window_arms_s"]]]:
        parts = [targets(cfg, m, w, int(cfg.space.hz)) for m in all_match_ids(cfg)]
        rows = pl.concat(parts).select(
            "match_id", (pl.col("ball_x_cm").cast(pl.Float32) / 100.0).alias("x_m"),
            (pl.col("ball_y_cm").cast(pl.Float32) / 100.0).alias("y_m"), "shot",
        )  # fmt: skip
        s = danger.fit_surface(rows)
        s.save(surface_path(cfg, w))
        log_stage(
            cfg.paths.outputs_root / "logs",
            "build_danger_surface",
            "done",
            window_s=w,
            rows=rows.height,
            shot_share=round(float(rows["shot"].mean()), 4),
        )


if __name__ == "__main__":
    app()
