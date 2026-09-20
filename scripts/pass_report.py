"""`docs/phase4_data.md`: the pass funnel and the inclusion-bias check (phase 4a).

    uv run python -m scripts.pass_report --config configs/paths.yaml

Reads the tables `scripts.build_pass_features` wrote plus its funnel counts from
`outputs/logs/build_pass_features.jsonl`, and answers three questions in order:

1. how many passes survive each filter, and why the rest go;
2. how the passes with a usable body differ from those without (pose follows the camera, so the
   difference is not random and must be stated with numbers, not adjectives);
3. how much the measured body actually differs from the fixed-shadow assumption — the quantity
   phase 4b's effect size is expressed in.
"""

import json
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan

app = typer.Typer(add_completion=False)
OUT = Path("docs/phase4_data.md")
FUNNEL_STEPS = (
    ("pass_events", "pass events (`player_possession` ending in a pass)"),
    ("outcome_known", "outcome in `{successful, unsuccessful}` (offside dropped)"),
    ("receiver_known", "intended receiver known (`player_targeted_id`)"),
    ("not_restart", "not a restart (throw-in, corner, free kick, goal kick, kick-off)"),
    ("not_fully_extrapolated", "not `fully_extrapolated`"),
    ("release_and_receiver", "ball and receiver tracked at the refined release"),
    ("pass_length", "pass length inside `passblock.[min,max]_pass_length_m`"),
)


def funnel_rows(cfg: Config) -> pl.DataFrame:
    """The per-match funnel counts, from the stage log (the last run of each match wins)."""
    path = cfg.paths.outputs_root / "logs" / "build_pass_features.jsonl"
    latest: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("event") == "done" and "match_id" in rec:
            latest[int(rec["match_id"])] = rec
    rows = []
    for step, label in FUNNEL_STEPS:
        counts = [rec.get(step) for rec in latest.values() if rec.get(step) is not None]
        rows.append({"step": label, "passes": sum(counts) if counts else None})
    return pl.DataFrame(rows)


def _share(df: pl.DataFrame, expr: pl.Expr) -> float | None:
    if df.height == 0:
        return None
    return float(df.select(expr.mean()).item())


def inclusion_bias(model: pl.DataFrame, half_length: float) -> pl.DataFrame:
    """Included vs excluded passes on the things that could confound a comparison."""
    rows = []
    for label, sub in (
        ("included (body usable)", model.filter(pl.col("body_ok"))),
        ("excluded", model.filter(~pl.col("body_ok"))),
        ("all", model),
    ):
        rows.append(
            {
                "set": label,
                "passes": sub.height,
                "completion": _share(sub, pl.col("completed").cast(pl.Float64)),
                "mean_length_m": _share(sub, pl.col("length_m").cast(pl.Float64)),
                "final_third": _share(
                    sub, (pl.col("origin_x_m") > half_length / 3).cast(pl.Float64)
                ),
                "lofted": _share(sub, (pl.col("height_class") == "lofted").cast(pl.Float64)),
                "mean_xpass_sc": _share(sub, pl.col("xpass_sc").cast(pl.Float64)),
                "nearest_def_m": _share(sub, pl.col("perp_dist_1").cast(pl.Float64)),
            }
        )
    return pl.DataFrame(rows)


def width_summary(per_def: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """How the measured lane width is distributed against the fixed-shadow constant."""
    w = per_def.filter(pl.col("width_union_m").is_not_null())
    fixed = float(cfg.passblock.fixed_shadow_width_m)
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    return pl.DataFrame(
        {
            "quantity": ["measured width (m)"] * len(q) + ["fixed assumption (m)"],
            "quantile": [f"p{int(v * 100)}" for v in q] + ["-"],
            "value": [float(w["width_union_m"].quantile(v)) for v in q] + [fixed],
        }
    )


def _fmt(value, digits=3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def table(df: pl.DataFrame, digits: int = 3) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(_fmt(v, digits) for v in row) + " |" for row in df.iter_rows()]
    return "\n".join([head, rule, *body])


def render(cfg: Config) -> str:
    root, pq = cfg.paths.derived_root, cfg.paths.parquet_root
    model = scan(root, "pass_model_table").collect()
    per_def = scan(root, "pass_defender_features").collect()
    passes = scan(root, "passes").collect()
    meta = scan(pq, "match_meta", model["match_id"].unique().to_list()).collect()
    half_length = float(meta["pitch_length_m"].mean()) / 2.0
    k = int(cfg.passblock.defenders_per_pass)

    n_measured = per_def.filter(pl.col("width_union_m").is_not_null()).height
    n_slots = {}
    for j in range(1, k + 1):
        real = [
            pl.col(f"body_usable_{i}").fill_null(False) | pl.col(f"padded_{i}").fill_null(True)
            for i in range(1, j + 1)
        ]
        n_slots[j] = model.filter(pl.all_horizontal(real)).height

    lines = [
        "# Phase 4a — the pass set and who is in it",
        "",
        "Generated by `scripts/pass_report.py`. Every number below is on the two matches that have",
        "3D pose; the 18 tracking-only matches are built by the same code with `--tracking-only`.",
        "",
        "## 1. Pass funnel",
        "",
        table(funnel_rows(cfg), digits=0),
        "",
        f"**{model.height:,} passes** enter the modelling table, completion "
        f"{float(model['completed'].mean()):.1%}. The release frame was refined on the 25 fps ball "
        f"for {float(passes['release_refined'].mean()):.1%} of them. The pass height comes from "
        f"the tracked ball's own flight for {float((passes['height_source'] == 'ball_z').mean()):.1%}"  # noqa: E501
        " of them and defaults to `ground` for the rest; the provider's `high_pass` flag is never "
        "read, because it is set only on completed passes (phase 4b deviation D1).",
        "",
        "## 2. How many passes have a usable body",
        "",
        "A slot is *usable* when phase 2's rule holds for that defender at the release. A",
        "**padded** slot (fewer lane defenders than `k`) is nothing to measure, so it cannot",
        "disagree with the baseline and counts as usable — the convention Phase 0 q10 used.",
        "",
        table(
            pl.DataFrame(
                {
                    "slots required": [f"first {j}" for j in range(1, k + 1)],
                    "passes": [n_slots[j] for j in range(1, k + 1)],
                    "share": [n_slots[j] / model.height for j in range(1, k + 1)],
                }
            )
        ),
        "",
        f"Strict version ({k} real defenders, all usable): "
        f"**{int(model['body_ok_strict'].sum()):,}** passes.",
        "",
        "## 3. Inclusion bias",
        "",
        "Pose exists only for players the camera saw, so the included set is not a random sample.",
        "",
        table(inclusion_bias(model, half_length)),
        "",
        "## 4. Measured body vs the fixed shadow",
        "",
        table(width_summary(per_def, cfg)),
        "",
        f"Measured lane widths across {n_measured:,} defender-passes. This spread is what the"
        " body-aware model has and the baseline does not; phase 4b reports its effect in"
        " centimetres.",
        "",
    ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(cfg), encoding="utf-8")
    typer.echo(f"wrote {OUT}")


if __name__ == "__main__":
    app()
