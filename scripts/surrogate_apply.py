"""Phase 6b step 15: the surrogate on every tracking match -> league-wide xGPpos per 90.

    uv run python -m scripts.surrogate_apply --config configs/paths.yaml

Fits the final models once on all pose training rows (`surrogate/apply.py`), predicts every 5 Hz
defender-frame of every match in `surrogate_features` (stage `surrogate_pred`, one file per match,
checkpointed), and aggregates with Phase 5's `exposure` + `per90` over the covered region to
`outputs/phase6/league_xgppos_per90.parquet`.

Whether those per-player numbers may be used as *rankings* is decided by `scripts.surrogate_eval`
(the pre-registered agreement rule); this stage produces them either way and says which.
"""

import json
import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import load_config
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import SurrogatePred
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram, rss_mb
from bodyshadow.shadow.evaluate import with_unique_possessions
from bodyshadow.surrogate.apply import fit_final, league_per90, predict_match

app = typer.Typer(add_completion=False)
STAGE = "surrogate_pred"
SECTIONS = ("data", "stream", "anthropometry", "geometry", "value", "surrogate", "pose", "pitch")
OUT = Path("outputs/phase6/league_xgppos_per90.parquet")
RESULTS = Path("outputs/phase6/results.json")


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    force: Annotated[bool, typer.Option(help="Discard existing predictions first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    table = with_unique_possessions(scan(root, "surrogate_train").collect(), cfg)
    t0 = time.perf_counter()
    fm = fit_final(table, cfg)
    log_stage(log_dir, "surrogate_apply", "fit", seconds=round(time.perf_counter() - t0, 1),
              **{f"rows_{k}": v for k, v in fm.n_rows.items()})  # fmt: skip
    del table

    ids = sorted(scan(root, "surrogate_features").select("match_id").unique().collect()["match_id"])
    for mid in ids:
        path = ck.match_path(root, STAGE, mid)
        if ck.chunk_done(path):
            continue
        assert_available_ram(cfg.runtime.min_free_ram_gb, f"surrogate_apply {mid}")
        t0 = time.perf_counter()
        pred = predict_match(scan(root, "surrogate_features", [mid]).collect(), fm)
        ck.write_chunk(pred, path, SurrogatePred)
        log_stage(log_dir, "surrogate_apply", "match", match_id=mid, rows=pred.height,
                  covered=round(float(pred["usable"].mean()), 4), rss_mb=round(rss_mb()),
                  seconds=round(time.perf_counter() - t0, 1))  # fmt: skip
    total = scan(root, STAGE).select(pl.len()).collect().item()
    ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)

    league = league_per90(cfg, [int(m) for m in ids])
    usable = None
    if RESULTS.is_file():
        usable = json.loads(RESULTS.read_text(encoding="utf-8"))["agreement"]["rankings_usable"]
    league = league.with_columns(
        pl.lit(usable, pl.Boolean).alias("rankings_usable"),
        pl.col("match_id").is_in([int(m) for m in cfg.data.pose_match_ids]).alias("pose_match"),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    league.write_parquet(OUT)
    players = league.group_by("player_id").agg(pl.col("match_id").n_unique().alias("matches"))
    log_stage(log_dir, "surrogate_apply", "success", rows=league.height,
              players=players.height, ranked=int(league["ranked"].sum()),
              players_2plus_matches=int((players["matches"] >= 2).sum()),
              rankings_usable=usable)  # fmt: skip


if __name__ == "__main__":
    app()
