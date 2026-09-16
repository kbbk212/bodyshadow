"""Goal-mouth occlusion for every defender-frame of the pose matches -> `occlusion` (phase 3c).

    uv run python -m scripts.compute_occlusion --config configs/paths.yaml

Reads `pose_clean` (5 Hz, normalised, ground-anchored) one sequence at a time, builds capsules,
and runs the geometry engine once per frame — one ball, one grid, every defender together. The
goal comes from each match's own pitch length (`match_meta`), not from `pitch.yaml`.

Needs `scripts.clean_pose`. Logs cull rate and defender-frames/s per sequence to
`outputs/logs/stage.jsonl`.
"""

import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.geometry.capsules import capsules_from_keypoints, radius_scale
from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import GoalGrid, goal_grid
from bodyshadow.geometry.occlusion import occlusion_frame
from bodyshadow.geometry.width import projected_width
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import Occlusion
from bodyshadow.io.stream import SequenceFrame, iter_by_sequence
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage

app = typer.Typer(add_completion=False)
SECTIONS = ("data", "stream", "pose", "anthropometry", "geometry", "pitch")
STAGE = "occlusion"


def facing(kp: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """`(D, 2)` horizontal body-facing unit vector from the hips, shoulders as fallback.

    Cheap here and a surrogate target for the optional phase 6 replication, so it is stored.
    """
    idx = {n: i for i, n in enumerate(names)}
    hips = kp[:, idx["lHip"]] - kp[:, idx["rHip"]]
    shoulders = kp[:, idx["lShoulder"]] - kp[:, idx["rShoulder"]]
    v = np.where(np.isnan(hips).any(axis=1, keepdims=True), shoulders, hips)
    out = np.stack([v[:, 1], -v[:, 0]], axis=1)  # z_hat x v, horizontal part
    n = np.linalg.norm(out, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (out / np.where(n > 0, n, np.nan)).astype(np.float32)


def _masked(name: str, values: np.ndarray, usable: np.ndarray) -> pl.Series:
    """A geometry column, null where the body was unusable or the ball was inside it."""
    return pl.Series(name, np.where(usable, values, np.nan).astype(np.float32)).fill_nan(None)


def sequence_rows(sf: SequenceFrame, grid: GoalGrid, scale: np.ndarray, cfg: Config) -> tuple:
    """`(rows, defender_frames, culled)` for one sequence — one geometry call per frame."""
    rows: list[pl.DataFrame] = []
    n_def = n_culled = 0
    for f, frame in enumerate(sf.frames):
        ball = sf.ball[f]
        if not np.isfinite(ball).all():
            continue
        present = np.flatnonzero(np.isfinite(sf.pose[f, :, :, 0]).any(axis=1))
        if present.size == 0:
            continue
        kp = sf.pose[f, present]
        caps, _ = capsules_from_keypoints(kp, sf.kp_names, cfg, scale=scale[present])
        res = occlusion_frame(ball, caps, grid, cfg)
        width = projected_width(caps, grid.centres.mean(axis=0) - ball)

        # phase 2 owns usability (bone flags, ground offset); geometry only adds "endpoints present"
        usable = caps.usable & (sf.usable[f, present] if sf.usable is not None else True)
        n_def += present.size
        n_culled += int(res.culled.sum())
        face = facing(kp, sf.kp_names)
        rows.append(
            pl.DataFrame(
                [
                    pl.Series("match_id", np.full(present.size, sf.match_id, dtype=np.int32)),
                    pl.Series("frame", np.full(present.size, frame, dtype=np.int32)),
                    pl.Series("player_id", sf.player_ids[present]),
                    _masked("omega", res.omega, usable),
                    _masked("omega_uniform", res.omega_uniform, usable),
                    _masked("blocked_sr", res.blocked_sr, usable),
                    _masked("projected_width_m", width.union_m, usable),
                    pl.Series("facing_cos", face[:, 0]).fill_nan(None),
                    pl.Series("facing_sin", face[:, 1]).fill_nan(None),
                    pl.Series("ball_inside", res.ball_inside),
                    pl.Series("culled", res.culled),
                ]
            )
        )
    if not rows:
        return None, 0, 0
    return pl.concat(rows), n_def, n_culled


def run_match(cfg: Config, match_id: int) -> dict:
    root = cfg.paths.derived_root
    clean_path = ck.chunk_path(root, "pose_clean", match_id, 0)
    if not clean_path.parent.exists():
        raise FileNotFoundError(f"{clean_path.parent} missing: run scripts.clean_pose first")
    meta = scan(cfg.paths.parquet_root, "match_meta", [match_id]).collect()
    goal = GoalFrame.canonical(cfg, float(meta["pitch_length_m"][0]))
    grid = goal_grid(goal, int(cfg.geometry.goal_grid.nx), int(cfg.geometry.goal_grid.nz))
    medians = scan(root, "player_bone_medians", [match_id]).collect()

    t0 = time.perf_counter()
    computed = written = defender_frames = culled = 0

    def done(m: int, s: int) -> bool:
        return ck.chunk_done(ck.chunk_path(root, STAGE, m, s))

    for sf in iter_by_sequence(cfg, match_id, skip=done, table="pose_clean"):
        scale = radius_scale(medians, sf.player_ids, cfg)
        rows, n_def, n_culled = sequence_rows(sf, grid, scale, cfg)
        if rows is not None:
            ck.write_chunk(rows, ck.chunk_path(root, STAGE, match_id, sf.sequence_id), Occlusion)
            written += rows.height
        computed += 1
        defender_frames += n_def
        culled += n_culled
    seconds = time.perf_counter() - t0
    return {
        "match_id": match_id,
        "sequences_computed": computed,
        "rows_written": written,
        "defender_frames": defender_frames,
        "cull_rate": round(culled / defender_frames, 4) if defender_frames else None,
        "defender_frames_per_s": round(defender_frames / seconds) if seconds else None,
        "seconds": round(seconds, 1),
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
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else [int(m) for m in cfg.data.pose_match_ids]
    for mid in ids[:limit] if limit else ids:
        log_stage(log_dir, "compute_occlusion", "done", **run_match(cfg, mid))
    total = scan(root, STAGE).select(pl.len()).collect().item()
    ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
