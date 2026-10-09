"""Supplementary, descriptive only: the counterfactual at the 51 real shots (phase 5b step 13).

    uv run python -m scripts.xgppos_shots --config configs/paths.yaml

One row per shot in the pose matches (`events.end_type == shot`), taken at the release frame
(`frame_end`, on the 5 Hz grid). Joined to `delta_v` when that frame is a defensive shooting-zone
frame with usable bodies. A table and a pool of figure candidates — no model, no outcome claim.
Writes `outputs/phase5/shots.parquet`. Needs `scripts.compute_xgppos`.
"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import load_config
from bodyshadow.io.convert import scan

app = typer.Typer(add_completion=False)


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    cfg = load_config(config)
    ids = [int(m) for m in cfg.data.pose_match_ids]
    step = int(cfg.data.tracking_fps) // int(cfg.stream.subsample_hz)
    shots = (
        scan(cfg.paths.parquet_root, "events", ids)
        .filter(pl.col("end_type").cast(pl.String) == "shot")
        .select(
            "match_id",
            "event_id",
            "player_id",
            "team_id",
            "lead_to_goal",
            "x_end_cm",
            "y_end_cm",
            (pl.col("frame_end") // step * step).cast(pl.Int32).alias("frame"),
        )  # fmt: skip
        .collect()
    )
    dv = scan(cfg.paths.derived_root, "delta_v", ids).collect()
    by_size = pl.col("dV").abs()
    per_frame = (
        dv.group_by("match_id", "frame")
        .agg(
            pl.col("base").first(),
            pl.col("V_meas").first(),
            pl.len().alias("usable_defenders"),
            (~pl.col("culled")).sum().alias("in_cone"),
            pl.col("dV").sum().alias("sum_dV"),
            pl.col("player_id").sort_by(by_size, descending=True).first().alias("top_player"),
            pl.col("dV").sort_by(by_size, descending=True).first().alias("top_dV"),
        )  # fmt: skip
        .with_columns((1 - pl.col("V_meas") / pl.col("base")).alias("threat_removed_share"))
    )
    out = shots.join(per_frame, on=["match_id", "frame"], how="left").with_columns(
        pl.col("base").is_not_null().alias("in_delta_v")
    )
    path = Path(cfg.paths.outputs_root) / "phase5" / "shots.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    typer.echo(
        f"{out.height} shots, {int(out['in_delta_v'].sum())} at a shooting-zone frame with usable "
        f"bodies -> {path}"
    )


if __name__ == "__main__":
    app()
