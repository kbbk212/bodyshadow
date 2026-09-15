"""Pose cleaning pass 1: per-player median bone lengths and height → `player_bone_medians`.

    uv run python -m scripts.bone_medians --config configs/paths.yaml            # all pose matches

Streams every sequence at the pose rate (swap repair needs consecutive frames), applies the error
mask, ground anchoring and swap repair, and writes 5 Hz bone-length and head-height samples per
sequence (`bone_samples`, `height_samples` — resumable). Then aggregates match-wide medians, MADs
and the height estimate. Needs `scripts.build_sequences`.
"""

import time
from pathlib import Path
from typing import Annotated

import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import BoneSamples, HeightSamples, PlayerBoneMedians
from bodyshadow.io.stream import iter_by_sequence
from bodyshadow.pose.bones import aggregate_medians, segment_list
from bodyshadow.pose.clean import bone_and_height_samples
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage

app = typer.Typer(add_completion=False)
SECTIONS = ("data", "stream", "pose", "anthropometry")
SAMPLES, HEIGHTS, MEDIANS = "bone_samples", "height_samples", "player_bone_medians"
STAGES = (HEIGHTS, SAMPLES, MEDIANS)


def run_match(cfg: Config, match_id: int, log_dir: Path) -> dict:
    root = cfg.paths.derived_root
    out = ck.match_path(root, MEDIANS, match_id)
    if ck.chunk_done(out):
        return {"match_id": match_id, "skipped": True}
    t0 = time.perf_counter()
    computed = 0

    def done(m: int, s: int) -> bool:
        return ck.chunk_done(ck.chunk_path(root, SAMPLES, m, s))

    for sf in iter_by_sequence(cfg, match_id, skip=done, subsample_hz=int(cfg.data.pose_fps)):
        bones, heights = bone_and_height_samples(sf, cfg)
        sid = sf.sequence_id
        ck.write_chunk(heights, ck.chunk_path(root, HEIGHTS, match_id, sid), HeightSamples)
        ck.write_chunk(bones, ck.chunk_path(root, SAMPLES, match_id, sid), BoneSamples)
        computed += 1
    names = [s[0] for s in segment_list(cfg.anthropometry.segments)]
    medians = aggregate_medians(
        scan(root, SAMPLES, [match_id]), scan(root, HEIGHTS, [match_id]), names, cfg
    )
    ck.write_chunk(medians, out, PlayerBoneMedians)
    players = medians.select("player_id", "height_est_m").unique()
    return {
        "match_id": match_id,
        "sequences_computed": computed,
        "players": players.height,
        "players_with_height": int(players["height_est_m"].is_not_null().sum()),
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
        stats = run_match(cfg, mid, log_dir)
        log_stage(log_dir, "bone_medians", "skip" if stats.get("skipped") else "done", **stats)
    rows = scan(root, MEDIANS).collect().height
    ck.mark_stage_success(root, MEDIANS, rows, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
