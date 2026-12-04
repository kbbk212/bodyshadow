"""Check one defender metric with the kit (phase 8).

    uv run python -m scripts.check_metric --config configs/paths.yaml --units my_metric.parquet \
        [--outcome my_outcome.parquet] [--placebo placebo_col] [--name "my metric"] --out outputs/kit/my_metric

`--units`: one row per player per match, columns `match_id, player_id, team_id, position_group, match_order,
value, weight` (Parquet or CSV). `--outcome`: `match_id, player_id, outcome`, oriented so that a good metric goes
with a higher outcome. Writes `report.md`, `figure.png` and `result.json` to `--out`. See `docs/kit.md`.
"""

import json
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import load_config
from bodyshadow.kit import KitInputError, check

app = typer.Typer(add_completion=False)


def read_table(path: Path) -> pl.DataFrame:
    if path.suffix.lower() == ".csv":
        return pl.read_csv(path)
    return pl.read_parquet(path)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    units: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Player-match table.")],
    out: Annotated[Path, typer.Option(help="Output directory.")],
    outcome: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Outcome table.")
    ] = None,
    placebo: Annotated[
        list[str] | None, typer.Option(help="Placebo column in --units (repeatable).")
    ] = None,
    name: Annotated[str, typer.Option(help="Metric name for the report.")] = "metric",
) -> None:
    cfg = load_config(config)
    try:
        report = check(
            read_table(units),
            cfg,
            outcome=read_table(outcome) if outcome else None,
            placebo=placebo or (),
            name=name,
        )
    except KitInputError as e:
        typer.echo(f"Input error: {e}", err=True)
        raise typer.Exit(2) from e
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report.to_markdown(), encoding="utf-8")
    report.figure(out / "figure.png")
    (out / "result.json").write_text(
        json.dumps(report.to_dict(), indent=1, default=float), encoding="utf-8"
    )
    typer.echo(f"{name}: {report.verdict} - {report.sentence}")
    typer.echo(f"Report: {(out / 'report.md').as_posix()}")


if __name__ == "__main__":
    app()
