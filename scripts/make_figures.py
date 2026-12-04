"""Phase 9: the README's two figures, from committed files only (no real data needed).

    uv run python -m scripts.make_figures --config configs/paths.yaml --only all

Figure 1 reads `figures.studies` (`docs/studies.yaml`); Figure 2 reads `figures.curve`
(`docs/matches_needed.json`: the 8a curve from `make demo` / `make matches-needed`, committed).
Writes to `figures.out_dir`.
"""

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from bodyshadow.config import load_config
from bodyshadow.viz.figures import figure1, figure2

app = typer.Typer(add_completion=False)
CHOICES = ("fig1", "fig2", "all")


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    only: Annotated[str, typer.Option(help="fig1, fig2 or all.")] = "all",
) -> None:
    if only not in CHOICES:
        raise typer.BadParameter(f"--only must be one of {CHOICES}")
    cfg = load_config(config)
    f = cfg.figures
    out = cfg.root / f.out_dir
    size = {"width_px": int(f.width_px), "dpi": int(f.dpi)}
    if only in ("fig1", "all"):
        studies = yaml.safe_load((cfg.root / f.studies).read_text(encoding="utf-8"))["studies"]
        typer.echo(figure1(studies, out / "fig1_survival.png", **size))
    if only in ("fig2", "all"):
        curve = json.loads((cfg.root / f.curve).read_text(encoding="utf-8"))
        p = figure2(
            curve, out / "fig2_matches_needed.png", median_matches=int(f.median_matches), **size
        )
        typer.echo(p)


if __name__ == "__main__":
    app()
