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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.kit import checks  # noqa: E402
from bodyshadow.kit.report import ACCENT, GRID, INK, MUTED  # noqa: E402
from bodyshadow.metrics import reliability as R  # noqa: E402
from bodyshadow.synth.units import generate_units  # noqa: E402

app = typer.Typer(add_completion=False)
SHADES = ("#9cc7b2", "#4f9a78", ACCENT)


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
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    try:
        for shade, s in zip(SHADES, res["skills"], strict=False):
            ax.plot(
                res["matches"],
                res["power"][str(s)],
                marker="o",
                ms=4,
                lw=2,
                color=shade,
                label=f"skill {s:g}",
            )
        ax.axhline(0.8, color=MUTED, lw=1, ls="--")
        ax.axvline(2, color=MUTED, lw=1, ls=":")
        ax.text(2.1, 0.03, "this dataset: median 2", color=MUTED, fontsize=8)
        ax.set_xscale("log")
        ax.set_xticks(res["matches"], [str(m) for m in res["matches"]])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Matches per player", color=INK)
        ax.set_ylabel("Chance the kit finds the skill", color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.legend(
            frameon=False,
            fontsize=8,
            title="Planted skill (noise SD of one match)",
            title_fontsize=8,
        )
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    finally:
        plt.close(fig)
    return path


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
