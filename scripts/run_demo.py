"""The demo: the metric kit on synthetic data (`make demo`, phase 8b). No SkillCorner data needed.

    uv run python -m scripts.run_demo --config configs/paths.demo.yaml [--clean]

1. Three synthetic leagues shaped like the open data (`synth.units.scenarios`): no skill; a small planted skill
   at this dataset's size (median two matches per player); the same skill with ten matches per player. Each goes
   through the kit with an outcome and a placebo; a report and figure per league.
2. How often the kit finds each league's skill over `synth.units.demo_repeats` fresh leagues.
3. The matches-needed curve.
4. Where each of the project's 16 real studies stopped (`docs/studies.yaml`).

Writes `<outputs>/` (`outputs/demo/`): `README.md` (the summary), one folder per league, `matches_needed.png`,
`timings.json`. Every number is synthetic except the study summary.
"""

import json
import shutil
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
import yaml

from bodyshadow.config import Config, load_config
from bodyshadow.kit import check, checks
from bodyshadow.synth.units import generate_units
from scripts import matches_needed

app = typer.Typer(add_completion=False)
REPO = Path(__file__).resolve().parents[1]
DESCRIBE = {
    "no_skill": "no skill planted; median two matches per player",
    "real_size": "a small skill planted; median two matches per player, like the open data",
    "rich": "the same small skill; ten matches per player",
}
MARK = {
    "pass": "pass",
    "fail": "FAIL",
    "underpowered": "too little data",
    "partial": "partly",
    "not_tested": "-",
    "not_reached": ".",
}


def leagues(cfg: Config, out: Path) -> list[dict]:
    rows = []
    for name, sc in cfg.synth.units["scenarios"].items():
        units, outcome = generate_units(
            cfg,
            float(sc["skill_sd"]),
            sc.get("matches_per_player"),
            float(sc["link"]),
            placebo=True,
        )
        r = check(units, cfg, outcome=outcome, placebo=["placebo"], name=name)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.md").write_text(r.to_markdown(), encoding="utf-8")
        r.figure(d / "figure.png")
        (d / "result.json").write_text(
            json.dumps(r.to_dict(), indent=1, default=float), encoding="utf-8"
        )
        rng = np.random.default_rng(int(cfg.synth.seed) + 99)
        reps = int(cfg.synth.units["demo_repeats"])
        found = 0
        for i in range(reps):
            u, _ = generate_units(
                cfg,
                float(sc["skill_sd"]),
                sc.get("matches_per_player"),
                seed=int(cfg.synth.seed) + 5000 + i,
            )
            found += matches_needed.passes_fast(
                checks.variants(checks.validate_units(u)), cfg, 500, rng
            )
        rows.append({"league": name, "about": DESCRIBE.get(name, ""), "verdict": r.verdict, "r_full_b": r.c1["b"]["r_full"], "p5_b": r.c1["b"]["p_lo_one_sided"],
                     "players_tested": r.c0["players_qualifying"], "found": found, "repeats": reps, "report": f"{name}/report.md"})  # fmt: skip
    return rows


def studies_table() -> tuple[str, list[dict]]:
    s = yaml.safe_load((REPO / "docs" / "studies.yaml").read_text(encoding="utf-8"))["studies"]
    head = "| Study | Data | Measurable | Stable | Beyond position | Beats placebo | Linked to outcome |\n|---|---|---|---|---|---|---|"
    body = [
        f"| {x['id']} {x['title']} | {x['data']} | "
        + " | ".join(MARK[v] for v in x["checks"].values())
        + " |"
        for x in s
    ]
    return "\n".join([head, *body]), s


def summary(rows: list[dict], curve: dict, studies_md: str, seconds: float) -> str:
    leagues_md = "\n".join(f"| {r['league']} | {r['about']} | `{r['verdict']}` | {r['r_full_b']:+.2f} | {r['found']} of {r['repeats']} | [{r['report']}]({r['report']}) |" for r in rows)  # fmt: skip
    m = curve["matches"]
    curve_md = "\n".join(
        f"| {s} | " + " | ".join(f"{p:.0%}" for p in curve["power"][str(s)]) + " |"
        for s in curve["skills"]
    )
    return f"""# Demo: does a defender metric survive?

Synthetic data only, except the last table. Run: `make demo` ({seconds:.0f} s).

## 1. The kit on three synthetic leagues

Each league copies the open data's structure (13 teams, 20 matches, about 11 players per team per match) and plants a
known player skill. The kit should find no skill where none was planted, usually miss a small one at this dataset's
size, and find it with more matches.

| League | What was planted | Verdict on this league | r_full, position removed | Found in fresh leagues |
|---|---|---|---|---|
{leagues_md}

Each league's full report and figure are in its folder. "Found" counts how often the stability check passes over fresh
leagues with the same settings.

## 2. How many matches before a real skill shows up?

Chance that the kit's stability check finds a planted skill (`matches_needed.png`); skill in units of one match's noise.

| Skill | {" | ".join(f"{x} matches" for x in m)} |
|---|{"---|" * len(m)}
{curve_md}

The open data has a median of **two** matches per player.

## 3. Where the project's 16 real studies stopped

From `docs/studies.yaml` (real results; see each study's results doc). "." means the study stopped at an earlier check.

{studies_md}

No study passes every check: no defender performance metric survived in this data. See `docs/kit.md` to run the kit on
your own metric, and `docs/pitfalls.md` for the traps behind these results.
"""


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    clean: Annotated[
        bool, typer.Option("--clean", help="Remove demo outputs instead of running.")
    ] = False,
) -> None:
    cfg = load_config(config)
    out = cfg.paths.outputs_root
    if clean:
        shutil.rmtree(out, ignore_errors=True)
        typer.echo(f"removed {out.as_posix()}")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0, times = time.perf_counter(), {}
    rows = leagues(cfg, out)
    times["leagues"] = round(time.perf_counter() - t0, 1)
    t1 = time.perf_counter()
    curve = matches_needed.curve(cfg)
    (out / "matches_needed.json").write_text(json.dumps(curve, indent=1), encoding="utf-8")
    matches_needed.figure(curve, out / "matches_needed.png")
    times["matches_needed"] = round(time.perf_counter() - t1, 1)
    studies_md, studies = studies_table()
    seconds = time.perf_counter() - t0
    times["total"] = round(seconds, 1)
    (out / "README.md").write_text(summary(rows, curve, studies_md, seconds), encoding="utf-8")
    (out / "timings.json").write_text(json.dumps(times, indent=1), encoding="utf-8")
    typer.echo("Synthetic leagues (numbers are synthetic):")
    for r in rows:
        typer.echo(
            f"  {r['league']:<10} {r['verdict']:<24} r_full {r['r_full_b']:+.2f}   found in {r['found']}/{r['repeats']} fresh leagues"
        )
    typer.echo(
        "Matches needed, small skill: "
        + ", ".join(
            f"{m}: {p:.0%}"
            for m, p in zip(curve["matches"], curve["power"][str(curve["skills"][0])], strict=True)
        )
    )
    typer.echo(f"Real studies: {len(studies)}, none passes every check.")
    typer.echo(f"Summary: {(out / 'README.md').as_posix()}  ({seconds:.0f} s)")


if __name__ == "__main__":
    app()
