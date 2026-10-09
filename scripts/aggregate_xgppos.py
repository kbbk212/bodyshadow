"""`delta_v` -> per-90 xGPpos per defender, per possession, per match (phase 5b).

    uv run python -m scripts.aggregate_xgppos --config configs/paths.yaml [--stage NAME]

Writes `outputs/phase5/xgppos_per90.parquet` (every outfield defender the pose stream saw; ranked
or flagged), `xgppos_per_possession.parquet` (Phase 7's odd/even split-half) and
`xgppos_per_match.parquet` (= per player here, one pose match each; written for symmetry with
Phase 6). A sweep arm (`--stage delta_v_<arm>`) writes `outputs/phase5/arms/<stage>.parquet`.

Needs `scripts.compute_xgppos`.
"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.metrics.aggregate import exposure, per90, per_possession
from bodyshadow.runtime import checkpoint as ck
from scripts.compute_xgppos import SECTIONS

app = typer.Typer(add_completion=False)
STAGE = "delta_v"


def out_dir(cfg: Config) -> Path:
    return Path(cfg.paths.outputs_root) / "phase5"


def aggregate(cfg: Config, stage: str = STAGE, exp: pl.DataFrame | None = None) -> pl.DataFrame:
    if not ck.stage_complete(cfg.paths.derived_root, stage, cfg, SECTIONS):
        raise FileNotFoundError(f"stage {stage} incomplete: run scripts.compute_xgppos first")
    ids = [int(m) for m in cfg.data.pose_match_ids]
    exp = exposure(cfg, ids) if exp is None else exp
    return per90(scan(cfg.paths.derived_root, stage, ids), exp, cfg)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    stage: Annotated[str, typer.Option(help="delta_v stage to aggregate.")] = STAGE,
) -> None:
    cfg = load_config(config)
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    ids = [int(m) for m in cfg.data.pose_match_ids]
    exp = exposure(cfg, ids)
    table = aggregate(cfg, stage, exp)
    if stage != STAGE:
        (out / "arms").mkdir(exist_ok=True)
        table.write_parquet(out / "arms" / f"{stage}.parquet")
        typer.echo(f"{stage}: {table.height} defenders, {int(table['ranked'].sum())} ranked")
        return
    table.write_parquet(out / "xgppos_per90.parquet")
    table.write_parquet(out / "xgppos_per_match.parquet")
    exp.write_parquet(out / "exposure.parquet")
    per_possession(scan(cfg.paths.derived_root, stage, ids), cfg, ids).write_parquet(
        out / "xgppos_per_possession.parquet"
    )
    typer.echo(f"{table.height} defenders, {int(table['ranked'].sum())} ranked -> {out}")


if __name__ == "__main__":
    app()
