"""2D surrogate features for every match, and the training table for the pose matches (phase 6a).

    uv run python -m scripts.build_surrogate_features --config configs/paths.yaml [--targets]

Stage `surrogate_features`: one file per match, every outfield defender-frame at 5 Hz, built from
the tracking file, `frame_meta`, `phases` and `sequences` only (`surrogate/features.py`). Runs on
any match, pose or not. Needs `scripts.build_sequences`.

With `--targets`, stage `surrogate_train` as well: for each pose match, the features joined to the
pose-derived targets (`occlusion`, `delta_v`; `surrogate/targets.py`), usable bodies only, thinned
to `surrogate.train_hz` per player. Needs `scripts.compute_occlusion` and `scripts.compute_xgppos`.
Row counts, join losses and file sizes go to `outputs/logs/stage.jsonl`.
"""

import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io import raw
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import SurrogateFeatures, SurrogateTrain
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import rss_mb
from bodyshadow.surrogate.features import match_features
from bodyshadow.surrogate.targets import attach_targets, select_2hz

app = typer.Typer(add_completion=False)
STAGE = "surrogate_features"
TRAIN = "surrogate_train"
SECTIONS = ("data", "stream", "anthropometry", "geometry", "value", "surrogate")
# the targets also depend on everything phases 2-5 hashed
TRAIN_SECTIONS = (*SECTIONS, "pose", "pitch")


def run_features(cfg: Config, match_id: int) -> dict:
    path = ck.match_path(cfg.paths.derived_root, STAGE, match_id)
    if ck.chunk_done(path):
        return {"match_id": match_id, "skipped": True}
    t0 = time.perf_counter()
    df = match_features(cfg, match_id)
    if df.height == 0:
        return {"match_id": match_id, "rows": 0}
    ck.write_chunk(df, path, SurrogateFeatures)
    return {
        "match_id": match_id,
        "rows": df.height,
        "players": df["player_id"].n_unique(),
        "canonical_omega_pos_share": round(float((df["canonical_omega"] > 0).mean()), 4),
        "in_camera_share": round(float(df["in_camera_view"].mean() or 0), 4),
        "mb_on_disk": round(path.stat().st_size / 2**20, 2),
        "rss_mb": round(rss_mb()),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def run_train(cfg: Config, match_id: int) -> dict:
    root = cfg.paths.derived_root
    path = ck.match_path(root, TRAIN, match_id)
    feats = scan(root, STAGE, [match_id])
    occ, dv = scan(root, "occlusion", [match_id]), scan(root, "delta_v", [match_id])
    usable, counts = attach_targets(feats, occ, dv)
    train = select_2hz(usable, float(cfg.surrogate.train_hz)).sort("frame", "player_id")
    ck.write_chunk(train, path, SurrogateTrain)
    return {
        "match_id": match_id,
        **counts,
        "train_rows": train.height,
        "train_players": train["player_id"].n_unique(),
        "train_omega_pos": int((train["omega"] > 0).sum()),
        "train_in_delta_v": int(train["in_delta_v"].sum()),
        "train_mb_on_disk": round(path.stat().st_size / 2**20, 2),
        "train_mb_in_ram": round(train.estimated_size() / 2**20, 2),
    }


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    targets: Annotated[
        bool, typer.Option(help="Also build the pose-match training table.")
    ] = False,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
    limit: Annotated[int | None, typer.Option(help="At most N matches.")] = None,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else raw.list_match_ids(cfg.paths.raw_root)
    ids = ids[:limit] if limit else ids
    for mid in ids:
        stats = run_features(cfg, mid)
        log_stage(log_dir, "build_surrogate_features", "skip" if stats.get("skipped") else "done",
                  **stats)  # fmt: skip
    total = scan(root, STAGE).select(pl.len()).collect().item()
    ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)
    if not targets:
        return

    # rebuilt every time: it is seconds of work and follows the target tables it reads
    ck.begin_stage(root, TRAIN, cfg, force=True, sections=TRAIN_SECTIONS)
    pose_ids = [m for m in ids if m in cfg.data.pose_match_ids]
    for mid in pose_ids:
        log_stage(log_dir, "build_surrogate_train", "done", **run_train(cfg, mid))
    total = scan(root, TRAIN).select(pl.len()).collect().item()
    ck.mark_stage_success(root, TRAIN, total, cfg, sections=TRAIN_SECTIONS)
    log_stage(log_dir, "build_surrogate_train", "success", matches=len(pose_ids), rows=total)


if __name__ == "__main__":
    app()
