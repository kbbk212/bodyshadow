"""Pose cleaning pass 2: every sequence of the pose matches → `pose_clean` (phase 2).

    uv run python -m scripts.clean_pose --config configs/paths.yaml             # all pose matches

Runs the full cleaning pipeline (`bodyshadow.pose.clean`) at the pose rate and writes, per
sequence, `pose_coverage` and `bone_cv` (for the report) and then `pose_clean` (the resume marker).
Needs `scripts.bone_medians`.
"""

import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import BoneCV, PoseClean, PoseCoverage
from bodyshadow.io.stream import iter_by_sequence
from bodyshadow.pose.clean import clean_sequence
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage

app = typer.Typer(add_completion=False)
SECTIONS = ("data", "stream", "pose", "anthropometry")
STAGES = ("pose_coverage", "bone_cv", "pose_clean")


def run_match(cfg: Config, match_id: int) -> dict:
    root = cfg.paths.derived_root
    medians_path = ck.match_path(root, "player_bone_medians", match_id)
    if not ck.chunk_done(medians_path):
        raise FileNotFoundError(f"{medians_path} missing: run scripts.bone_medians first")
    medians = scan(root, "player_bone_medians", [match_id]).collect()
    t0 = time.perf_counter()
    computed = rows = 0

    def done(m: int, s: int) -> bool:
        return ck.chunk_done(ck.chunk_path(root, "pose_clean", m, s))

    for sf in iter_by_sequence(cfg, match_id, skip=done, subsample_hz=int(cfg.data.pose_fps)):
        res = clean_sequence(sf, medians, cfg)
        sid = sf.sequence_id
        coverage_path = ck.chunk_path(root, "pose_coverage", match_id, sid)
        ck.write_chunk(res.coverage, coverage_path, PoseCoverage)
        ck.write_chunk(res.bone_cv, ck.chunk_path(root, "bone_cv", match_id, sid), BoneCV)
        ck.write_chunk(res.rows, ck.chunk_path(root, "pose_clean", match_id, sid), PoseClean)
        computed += 1
        rows += res.rows.height
    cov = scan(root, "pose_coverage", [match_id]).select(
        pl.len().alias("defender_frames"), pl.col("usable").mean().alias("usable_share")
    )
    summary = cov.collect().row(0, named=True)
    return {
        "match_id": match_id,
        "sequences_computed": computed,
        "rows_written": rows,
        "defender_frames": summary["defender_frames"],
        "usable_share": round(float(summary["usable_share"] or 0.0), 4),
        "seconds": round(time.perf_counter() - t0, 1),
    }


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
    limit: Annotated[int | None, typer.Option(help="At most N matches.")] = None,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    for stage in STAGES:
        ck.begin_stage(root, stage, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else [int(m) for m in cfg.data.pose_match_ids]
    for mid in ids[:limit] if limit else ids:
        log_stage(log_dir, "clean_pose", "done", **run_match(cfg, mid))
    total = scan(root, "pose_clean").select(pl.len()).collect().item()
    ck.mark_stage_success(root, "pose_clean", total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
