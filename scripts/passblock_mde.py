"""Minimum detectable effect for the phase 4b pass-completion comparison.

    uv run python -m scripts.passblock_mde --config configs/paths.yaml

Runs **before** any real-data model is fitted, and its result goes into
`docs/phase4_analysis_plan.md`. Synthetic replicates are generated at the real design — the number
of usable passes, the real completion rate and the real possession structure — with a planted body
effect of increasing size, and the exact phase 4b pipeline is run on each. The MDE is the smallest
planted effect that the design detects in at least `passblock.mde_power` of replicates.

Only the *shape* of the real data is read here (row count, completion rate, possession sizes); no
model touches a real pass until `scripts/passblock_eval.py` runs.

Writes `outputs/phase4/mde.json` and prints the power curve.
"""

import json
import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.metrics import scoring
from bodyshadow.runtime.logging import log_stage
from bodyshadow.shadow import evaluate
from bodyshadow.synth.passes import planted_gap_swing_m

app = typer.Typer(add_completion=False)


def comparison_set(cfg: Config) -> pl.DataFrame:
    """The passes phase 4b compares on: every real lane slot has a usable body.

    Possession ids are made match-unique here for the same reason the evaluation does it: the
    simulation has to reproduce the *real* cluster structure, and possession ids collide between
    the two fixtures (389 distinct possessions, not the 311 the raw column suggests).
    """
    ids = [int(m) for m in cfg.data.pose_match_ids]
    scanned = scan(cfg.paths.derived_root, "pass_model_table", ids)
    table = scanned.filter(pl.col("body_ok")).collect()
    return evaluate.with_unique_possessions(table, cfg)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    reps: Annotated[int | None, typer.Option(help="Override passblock.mde_sim_reps.")] = None,
) -> None:
    cfg = load_config(config)
    pb = cfg.passblock
    table = comparison_set(cfg)
    n_reps = int(reps if reps is not None else pb.mde_sim_reps)
    betas = [float(b) for b in pb.mde_betas]

    t0 = time.perf_counter()
    result = scoring.minimum_detectable_effect(
        n=table.height,
        base_rate=float(table["completed"].mean()),
        possessions=table["possession_id"].to_numpy(),
        betas=betas,
        reps=n_reps,
        cfg=cfg,
        bootstrap_reps=int(pb.mde_bootstrap_reps),
        power=float(pb.mde_power),
    )
    result["seconds"] = round(time.perf_counter() - t0, 1)
    # Each planted beta1 in logits per metre of lane gap, restated as the percentage-point gap in
    # completion between facing a p10-wide and a p90-wide nearest defender: the coach's units.
    swing = planted_gap_swing_m()
    rate = result["base_rate"]
    result["pp_per_beta"] = {b: 100.0 * b * swing * rate * (1.0 - rate) for b in betas}
    result["gap_swing_m"] = swing

    out = cfg.paths.outputs_root / "phase4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mde.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    log_stage(cfg.paths.outputs_root / "logs", "passblock_mde", "done", mde=result["mde"])

    print(f"N = {result['n']}, possessions = {result['n_possessions']}, "
          f"base rate = {result['base_rate']:.3f}, reps = {n_reps}")  # fmt: skip
    print("beta1   p10->p90 pp   power   median delta log-loss")
    for beta in betas:
        print(
            f"{beta:5.2f}   {result['pp_per_beta'][beta]:11.1f}   "
            f"{result['power'][beta]:5.2f}   {result['delta'][beta]:+.4f}"
        )
    print(f"MDE (power {result['target_power']:.0%}): beta1 = {result['mde']}")


if __name__ == "__main__":
    app()
