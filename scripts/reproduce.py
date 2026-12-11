"""Rebuild every study's results from the real data, in the recorded order (phase 8b).

    uv run python -m scripts.reproduce --config configs/paths.yaml               # everything
    uv run python -m scripts.reproduce --config configs/paths.yaml --only 7m     # one study and what it needs
    uv run python -m scripts.reproduce --config configs/paths.yaml --list        # the stages, without running

Each stage is the study's own command, run as a subprocess. Stages that write tables skip work they have already
checkpointed, so a rerun is cheap and a killed run resumes. Stops at the first failure with the stage's name;
writes `<outputs>/reproduce.json` with the time per stage. Needs the data: `make data` (or `--fetch`).
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from bodyshadow.config import load_config

app = typer.Typer(add_completion=False)

# Each entry: (module, extra args). Prerequisites are named, so a study's chain is its prerequisites, then its own.
DATA = [("convert_match", []), ("build_sequences", [])]
STEPS: dict[str, tuple[list[str], list[tuple[str, list[str]]]]] = {
    "data": ([], DATA),
    "pose": (["data"], [("bone_medians", []), ("clean_pose", []), ("pose_report", []), ("compute_occlusion", [])]),
    "4b": (["pose"], [("build_pass_features", []), ("pass_report", []), ("passblock_mde", []), ("passblock_eval", [])]),
    "5": (["pose"], [("value_components", []), ("compute_xgppos", []), ("aggregate_xgppos", []), ("sensitivity", []), ("xgppos_shots", [])]),
    "6": (["5"], [("build_surrogate_features", ["--targets"]), ("surrogate_feature_doc", []), ("surrogate_eval", []), ("surrogate_apply", [])]),
    "7": (["4b", "6"], [("validate", [])]),
    "7b": (["7"], [("build_cover_shadow", []), ("build_cover_shadow", ["--instant", "pass_moment"]), ("build_cover_shadow", ["--instant", "every_5hz"]), ("build_cover_shadow", ["--origin", "carrier"]), ("shadow_eval", [])]),
    "7c": (["7"], [("build_engagements", []), ("facing_eval", [])]),
    "7e": (["7c"], [("pcoe_eval", [])]),
    "7d": (["7e"], [("build_press_shadow", []), ("press_eval", [])]),
    "7f": (["7e"], [("reach_calibration", []), ("build_pass_opportunities", []), ("ioe_eval", [])]),
    "7k": (["7c"], [("build_closeups", []), ("posture_eval", [])]),
    "7l": (["7k"], [("posture_bridge", [])]),
    "7j": (["7d"], [("build_behaviours", []), ("behaviour_eval", [])]),
    "7i": (["7e"], [("build_danger_surface", []), ("build_space_values", []), ("build_space_values", ["--arms"]), ("space_eval", [])]),
    "7g": (["7f", "7i"], [("build_reactions", []), ("reaction_eval", [])]),
    "7h": (["7f"], [("build_head_scans", []), ("head_scan_eval", []), ("head_scan_flips", []), ("scan_profile", [])]),
    "7m": (["data"], [("build_backline", []), ("backline_eval", [])]),
    "kit": (["7e", "7f", "7g", "7i", "7m"], [("kit_regression", [])]),
}  # fmt: skip
ALL = [
    "4b",
    "5",
    "6",
    "7",
    "7b",
    "7c",
    "7d",
    "7e",
    "7f",
    "7g",
    "7h",
    "7i",
    "7j",
    "7k",
    "7l",
    "7m",
    "kit",
]


def chain(study: str, seen: set[str] | None = None) -> list[tuple[str, list[str]]]:
    """The ordered, de-duplicated stages for `study`, prerequisites first."""
    seen = set() if seen is None else seen
    out: list[tuple[str, list[str]]] = []
    if study in seen:
        return out
    seen.add(study)
    needs, own = STEPS[study]
    for n in needs:
        out += chain(n, seen)
    return out + own


def plan(studies: list[str]) -> list[tuple[str, list[str]]]:
    seen: set[str] = set()
    out: list[tuple[str, list[str]]] = []
    for s in studies:
        out += chain(s, seen)
    return out


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    only: Annotated[list[str] | None, typer.Option(help="Study id (repeatable), e.g. 7m.")] = None,
    fetch: Annotated[
        bool, typer.Option(help="Download the data first (scripts.fetch_data).")
    ] = False,
    no_pose: Annotated[
        bool, typer.Option(help="With --fetch: tracking only (enough for 7m).")
    ] = False,
    list_only: Annotated[bool, typer.Option("--list", help="Print the stages and stop.")] = False,
) -> None:
    cfg = load_config(config)
    unknown = [s for s in only or [] if s not in STEPS]
    if unknown:
        raise typer.BadParameter(f"unknown study {unknown}; choose from {list(STEPS)}")
    stages = plan(list(only) if only else ALL)
    if fetch:
        stages = [("fetch_data", ["--no-pose"] if no_pose else []), *stages]
    if list_only:
        for i, (m, a) in enumerate(stages, 1):
            typer.echo(f"{i:2d}. {m} {' '.join(a)}".rstrip())
        return
    times = []
    for m, a in stages:
        cmd = [sys.executable, "-m", f"scripts.{m}", "--config", str(config), *a]
        typer.echo(f"--> {m} {' '.join(a)}".rstrip())
        t0 = time.perf_counter()
        code = subprocess.call(cmd)
        times.append(
            {"stage": m, "args": a, "seconds": round(time.perf_counter() - t0, 1), "exit": code}
        )
        out = cfg.paths.outputs_root / "reproduce.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(times, indent=1), encoding="utf-8")
        if code != 0:
            typer.echo(f"FAILED at {m} (exit {code})", err=True)
            raise typer.Exit(code)
    typer.echo(f"done: {len(stages)} stages, {sum(t['seconds'] for t in times) / 60:.1f} min")


if __name__ == "__main__":
    app()
