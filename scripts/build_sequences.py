"""Phases of play → `sequences` + `frame_labels` per match (phase 1).

    uv run python -m scripts.build_sequences --config configs/paths.yaml               # all matches
    uv run python -m scripts.build_sequences --config configs/paths.yaml --match-id 1925299

Writes `{derived_root}/{sequences,frame_labels}/match_id=N/part-0.parquet`; logs counts (phases,
fallback sequences, micro-sequences dropped, possessions, labelled share) to outputs/logs.
"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io import convert, phases, raw
from bodyshadow.io.schemas import FrameLabels, Sequences
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram

app = typer.Typer(add_completion=False)
SECTIONS = ("data", "stream")
STAGES = ("sequences", "frame_labels")


def build_match(cfg: Config, match_id: int, force: bool = False) -> dict:
    """Build and write both tables for one match; returns the logged stats."""
    root = cfg.paths.derived_root
    paths = {s: ck.match_path(root, s, match_id) for s in STAGES}
    if not force and all(ck.chunk_done(p) for p in paths.values()):
        return {"match_id": match_id, "skipped": True}
    assert_available_ram(cfg.runtime.min_free_ram_gb, f"build_sequences {match_id}")
    seqs, labels, stats = phases.build_match_tables(cfg, match_id)
    ck.write_chunk(seqs, paths["sequences"], Sequences)
    ck.write_chunk(labels, paths["frame_labels"], FrameLabels)
    return {"match_id": match_id, **stats}


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Recompute even if outputs exist.")] = False,
    limit: Annotated[int | None, typer.Option(help="At most N matches.")] = None,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    for stage in STAGES:
        ck.begin_stage(root, stage, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else raw.list_match_ids(cfg.paths.raw_root)
    if limit:
        ids = ids[:limit]
    totals = dict.fromkeys(STAGES, 0)
    for mid in ids:
        stats = build_match(cfg, mid, force=False)  # --force already cleared the stage dirs
        log_stage(log_dir, "build_sequences", "skip" if stats.get("skipped") else "done", **stats)
    for stage in STAGES:
        totals[stage] = convert.scan(root, stage).select(pl.len()).collect().item()
        ck.mark_stage_success(root, stage, totals[stage], cfg, sections=SECTIONS)
    log_stage(log_dir, "build_sequences", "success", matches=len(ids), **totals)


if __name__ == "__main__":
    app()
