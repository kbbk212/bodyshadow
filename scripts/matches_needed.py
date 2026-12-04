"""Phase 8a: how many matches per player before a real skill shows up.

    uv run python -m scripts.matches_needed --config configs/paths.demo.yaml

For each number of matches per player and each planted skill size (`synth.units.curve`), generates synthetic
leagues and records how often the kit's stability check (C1, position removed) passes. Synthetic data only; writes
`<outputs>/matches_needed.json` and `<outputs>/matches_needed.png`.
"""

import json
import time
from pathlib import Path
from typing import Annotated

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.kit import checks  # noqa: E402
from bodyshadow.metrics import reliability as R  # noqa: E402
from bodyshadow.synth.units import generate_units  # noqa: E402
from bodyshadow.viz.figures import figure2  # noqa: E402

app = typer.Typer(add_completion=False)


def passes_fast(d: pl.DataFrame, cfg: Config, boots: int, rng: np.random.Generator) -> bool:
    """C1 (b) with a vectorised bootstrap: the same rule as `checks.stability`, fewer draws."""
    h = R.halves(checks._units(d, "b"), "odd_even", float(cfg.kit.min_half_weight), 2)
    a, b = h["a"].to_numpy(), h["b"].to_numpy()
    if a.size < 3:
        return False
    idx = rng.integers(0, a.size, (boots, a.size))
    x, y = a[idx], b[idx]
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (x * y).sum(axis=1) / np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))
        full = 2 * r / (1 + r)
    full = full[np.isfinite(full)]
    return bool(full.size and np.percentile(full, 100 * float(cfg.kit.one_sided_q)) > 0)


def curve(cfg: Config) -> dict:
    c = cfg.synth.units["curve"]
    rng = np.random.default_rng(int(cfg.synth.seed) + 7)
    out = {
        "matches": list(c["matches"]),
        "skills": list(c["skills"]),
        "reps": int(c["reps"]),
        "power": {},
    }
    for s in c["skills"]:
        row = []
        for m in c["matches"]:
            hits = 0
            for i in range(int(c["reps"])):
                u, _ = generate_units(
                    cfg, float(s), int(m), seed=int(cfg.synth.seed) + 1000 * int(m) + i
                )
                hits += passes_fast(
                    checks.variants(checks.validate_units(u)), cfg, int(c["bootstrap_reps"]), rng
                )
            row.append(hits / int(c["reps"]))
        out["power"][str(s)] = row
    return out


def figure(res: dict, path: Path) -> Path:
    """The curve, drawn by the README's Figure 2 function (one style for the demo and the README)."""
    return figure2(res, path, width_px=960, dpi=150)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    t0 = time.perf_counter()
    res = curve(cfg)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out = cfg.paths.outputs_root
    out.mkdir(parents=True, exist_ok=True)
    (out / "matches_needed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    figure(res, out / "matches_needed.png")
    typer.echo(json.dumps(res["power"]) + f"  ({res['seconds']} s)")


if __name__ == "__main__":
    app()
