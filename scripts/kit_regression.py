"""Phase 8: the kit against the registered trait tests of the studies.

    uv run python -m scripts.kit_regression --config configs/paths.yaml

Feeds each study's saved player-match table (7e, 7f, 7g, 7i) and 7m's team-match table to the kit's C1 with that
study's settings, and compares `r_full` and the one-sided 5th percentile with the study's `results.json`. Needs the
real-data outputs; writes `outputs/kit/regression.json` and exits non-zero on any difference above 0.01.
"""

import json
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.kit import checks
from scripts import backline_eval as be
from scripts.validate import match_order

app = typer.Typer(add_completion=False)
TOLERANCE = 0.01
# study -> (min weight per half, bootstrap reps, variants compared); 7e used Phase 7's engine with 10 units per half
SETTINGS = {"7e": (10.0, 2000, "abc"), "7f": (30.0, 2000, "abc"), "7g": (30.0, 2000, "abc"), "7i": (30.0, 2000, "abc"), "7m": (30.0, 2000, "a")}  # fmt: skip


class _Patched:
    """`cfg` with its `kit` section replaced."""

    def __init__(self, cfg: Config, kit: dict):
        self._cfg = cfg
        self.kit = type("Kit", (), kit)

    def __getattr__(self, name: str):
        return getattr(self._cfg, name)


def units_of(cfg: Config, study: str, order: dict[int, int]) -> pl.DataFrame:
    if study == "7m":
        root = cfg.paths.derived_root
        d = scan(root, "backline_moments").collect().filter(pl.col("measured"))
        tm = be.team_matches(d, be.expected(d, "break_5s", cfg), "break_5s", cfg)
        u = tm.select("match_id", pl.col("team_id").alias("player_id"), "team_id", pl.lit("team").alias("position_group"), pl.col("a").alias("value"), pl.col("n").cast(pl.Float64).alias("weight"))  # fmt: skip
    else:
        pm = pl.read_parquet(cfg.paths.outputs_root / f"phase{study}" / "player_matches.parquet")
        u = pm.select("match_id", "player_id", "team_id", pl.col("position_group").cast(pl.String), pl.col("a").alias("value"), pl.col("n").cast(pl.Float64).alias("weight"), "team_mean")  # fmt: skip
    return u.with_columns(
        pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("match_order")
    )


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    order = match_order(cfg)
    out, worst = {}, 0.0
    for study, (min_half, reps, variants) in SETTINGS.items():
        kcfg = _Patched(cfg, {**{k: getattr(cfg.kit, k) for k in ("min_players", "bound_warn", "one_sided_q", "power", "seed")}, "min_half_weight": min_half, "bootstrap_reps": reps})  # fmt: skip
        u = checks.validate_units(units_of(cfg, study, order))
        d = checks.variants(u)
        reg = json.loads(
            (cfg.paths.outputs_root / f"phase{study}" / "results.json").read_text(encoding="utf-8")
        )["t1"]
        out[study] = {}
        for v in variants:
            k = checks.stability(d, v, kcfg)
            r = reg[v]
            r_lo = r.get("p_lo_one_sided", r.get("r_full_lo"))
            diff = max(
                abs(k["r_full"] - r["r_full"]),
                abs(k["p_lo_one_sided"] - r_lo) if study != "7e" else 0.0,
            )
            worst = max(worst, abs(k["r_full"] - r["r_full"]), diff)
            out[study][v] = {"kit_r_full": k["r_full"], "registered_r_full": r["r_full"], "kit_p5": k["p_lo_one_sided"], "registered_p5": r_lo, "kit_n": k["n"], "registered_n": r["n"], "max_diff": diff}  # fmt: skip
            typer.echo(
                f"{study} ({v}): kit r_full {k['r_full']:+.4f} p5 {k['p_lo_one_sided']:+.4f} n {k['n']} | registered {r['r_full']:+.4f} p5 {r_lo:+.4f} n {r['n']}"
            )
    path = cfg.paths.outputs_root / "kit" / "regression.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"tolerance": TOLERANCE, "worst": worst, "studies": out}, indent=1),
        encoding="utf-8",
    )
    typer.echo(f"worst difference {worst:.4f} (tolerance {TOLERANCE})")
    if worst > TOLERANCE:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
