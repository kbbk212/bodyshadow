"""Throughput benchmark for the geometry engine (phase 3c acceptance criterion 5).

    uv run python -m scripts.bench_occlusion --config configs/paths.yaml

Two workloads, both timed **excluding I/O** (every frame is materialised first):

(a) *realistic* — real `pose_clean` frames when the derived table exists, else synthetic frames with
    4-8 defenders drawn uniformly within `stream.defender_radius_m` of the ball in the attacking
    half. This is the workload the criterion is about.
(b) *worst case* — every defender placed inside the ball-goal cone, so the frame cull can remove
    nothing and every capsule is tested.

Appends one JSON line per workload to `outputs/logs/bench.jsonl` with the throughput, the cull rate,
the grid, `ray_chunk`, the CPU and the git SHA.
"""

import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.geometry.capsules import capsules_from_keypoints
from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import GoalGrid, goal_grid
from bodyshadow.geometry.occlusion import occlusion_frame
from bodyshadow.geometry.width import projected_width
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import JOINTS
from bodyshadow.runtime.logging import log_stage

app = typer.Typer(add_completion=False)
DEFAULT_FRAMES = 400
SYNTH_DEFENDERS = (4, 8)
PITCH_LENGTH_M = 105.0


@dataclass
class Frame:
    ball: np.ndarray  # (3,)
    kp: np.ndarray  # (D, K, 3)
    names: tuple[str, ...]


def _synthetic_body(rng: np.random.Generator, x: float, y: float) -> np.ndarray:
    """One standing skeleton in the provider's joint layout, at `(x, y)` on the pitch."""
    kp = np.full((len(JOINTS), 3), np.nan, dtype=np.float32)
    heights = {
        "nose": 1.62, "neck": 1.50, "lEar": 1.60, "rEar": 1.60, "lShoulder": 1.45,
        "rShoulder": 1.45, "lElbow": 1.15, "rElbow": 1.15, "lWrist": 0.88, "rWrist": 0.88,
        "midHip": 0.95, "lHip": 0.95, "rHip": 0.95, "lKnee": 0.52, "rKnee": 0.52,
        "lAnkle": 0.10, "rAnkle": 0.10, "lHeel": 0.05, "rHeel": 0.05, "lBigToe": 0.03,
        "rBigToe": 0.03,
    }  # fmt: skip
    lateral = {"lShoulder": 0.20, "rShoulder": -0.20, "lElbow": 0.22, "rElbow": -0.22,
               "lWrist": 0.22, "rWrist": -0.22, "lHip": 0.12, "rHip": -0.12, "lKnee": 0.12,
               "rKnee": -0.12, "lAnkle": 0.12, "rAnkle": -0.12, "lHeel": 0.12, "rHeel": -0.12,
               "lBigToe": 0.12, "rBigToe": -0.12, "lEar": 0.08, "rEar": -0.08}  # fmt: skip
    swing = rng.uniform(-0.2, 0.2)
    for name, z in heights.items():
        i = JOINTS.index(name)
        kp[i] = (x + (swing if "Knee" in name or "Ankle" in name else 0.0),
                 y + lateral.get(name, 0.0), z)  # fmt: skip
    return kp


def synthetic_frames(cfg: Config, n: int, worst_case: bool, seed: int = 0) -> list[Frame]:
    rng = np.random.default_rng(seed)
    goal_x = PITCH_LENGTH_M / 2
    radius = float(cfg.stream.defender_radius_m)
    frames = []
    for _ in range(n):
        ball = np.array(
            [rng.uniform(goal_x - 35, goal_x - 8), rng.uniform(-20, 20), 0.11], dtype=np.float32
        )
        d = rng.integers(*SYNTH_DEFENDERS)
        kp = []
        for _ in range(d):
            if worst_case:  # on the segment from the ball to a random point of the goal mouth
                target = np.array([goal_x, rng.uniform(-3.5, 3.5)], dtype=np.float32)
                t = rng.uniform(0.15, 0.9)
                pos = ball[:2] + t * (target - ball[:2])
            else:
                angle, dist = rng.uniform(0, 2 * np.pi), rng.uniform(1.0, radius)
                pos = ball[:2] + dist * np.array([np.cos(angle), np.sin(angle)])
            kp.append(_synthetic_body(rng, float(pos[0]), float(pos[1])))
        frames.append(Frame(ball=ball, kp=np.stack(kp), names=JOINTS))
    return frames


def real_frames(cfg: Config, n: int) -> list[Frame] | None:
    """Frames rebuilt from the derived `pose_clean` table, if it has been computed."""
    root = cfg.paths.derived_root
    if not (root / "pose_clean").exists():
        return None
    mid = int(cfg.data.pose_match_ids[0])
    labels = (
        scan(root, "frame_labels", [mid])
        .select("frame", "ball_x_cm", "ball_y_cm", "ball_z_cm")
        .drop_nulls()
        .collect()
    )
    ball_of = {int(f): (x / 100.0, y / 100.0, z / 100.0) for f, x, y, z in labels.iter_rows()}
    pose = (
        scan(root, "pose_clean", [mid])
        .select("frame", "player_id", "kp", "x_cm", "y_cm", "z_cm")
        .collect()
    )
    frames = []
    for (frame,), rows in pose.group_by("frame", maintain_order=True):
        if frame not in ball_of:
            continue
        pids = rows["player_id"].unique().sort().to_numpy()
        idx = {int(p): i for i, p in enumerate(pids)}
        kp = np.full((pids.size, len(JOINTS), 3), np.nan, dtype=np.float32)
        di = np.array([idx[int(p)] for p in rows["player_id"]])
        ki = rows["kp"].to_numpy().astype(int)
        for axis, col in enumerate(("x_cm", "y_cm", "z_cm")):
            kp[di, ki, axis] = rows[col].to_numpy() / 100.0
        frames.append(Frame(ball=np.array(ball_of[frame], np.float32), kp=kp, names=JOINTS))
        if len(frames) >= n:
            break
    return frames or None


def run_workload(frames: list[Frame], grid: GoalGrid, cfg: Config) -> dict:
    """Time the engine over prepared frames: capsules, cull, rays, Omega, width. No I/O."""
    direction = grid.centres.mean(axis=0)
    defender_frames = culled = 0
    t0 = time.perf_counter()
    for fr in frames:
        caps, _ = capsules_from_keypoints(fr.kp, fr.names, cfg)
        res = occlusion_frame(fr.ball, caps, grid, cfg)
        projected_width(caps, direction - fr.ball)
        defender_frames += caps.n_owners
        culled += int(res.culled.sum())
    seconds = time.perf_counter() - t0
    return {
        "frames": len(frames),
        "defender_frames": defender_frames,
        "defender_frames_per_s": round(defender_frames / seconds),
        "cull_rate": round(culled / defender_frames, 4) if defender_frames else None,
        "seconds": round(seconds, 2),
    }


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - no git in the sandbox
        return None


def benchmark(cfg: Config, n_frames: int, seed: int = 0) -> list[dict]:
    goal = GoalFrame.canonical(cfg, PITCH_LENGTH_M)
    nx, nz = int(cfg.geometry.goal_grid.nx), int(cfg.geometry.goal_grid.nz)
    grid = goal_grid(goal, nx, nz)
    common = {
        "grid": f"{nx}x{nz}",
        "ray_chunk": int(cfg.geometry.ray_chunk),
        "cpu": platform.processor() or platform.machine(),
        "git_sha": _git_sha(),
    }
    realistic = real_frames(cfg, n_frames)
    source = "pose_clean" if realistic else "synthetic"
    if realistic is None:
        realistic = synthetic_frames(cfg, n_frames, worst_case=False, seed=seed)
    out = [
        {"workload": "realistic", "source": source, **run_workload(realistic, grid, cfg), **common},
        {
            "workload": "worst_case",
            "source": "synthetic",
            **run_workload(synthetic_frames(cfg, n_frames, worst_case=True, seed=seed), grid, cfg),
            **common,
        },
    ]
    return out


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    frames: Annotated[int, typer.Option(help="Frames per workload.")] = DEFAULT_FRAMES,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    cfg = load_config(config)
    log_dir = cfg.paths.outputs_root / "logs"
    rows = benchmark(cfg, frames, seed)
    for row in rows:
        log_stage(log_dir, "bench", row["workload"], **row)
    typer.echo(pl.DataFrame(rows).select(
        "workload", "source", "frames", "defender_frames", "defender_frames_per_s",
        "cull_rate", "seconds",
    ))  # fmt: skip


if __name__ == "__main__":
    app()
