"""Measured vs canonical body for every shooting-zone defender-frame -> `delta_v` (phase 5b).

    uv run python -m scripts.compute_xgppos --config configs/paths.yaml [--stage NAME]

Streams `pose_clean` one sequence at a time; for every 5 Hz frame with the ball in shooting range
(`base(ball) > 0`) runs `value.counterfactual.counterfactual_frame` once for all the defending
team's usable outfield bodies, and writes one `delta_v` row per usable defender plus the packed hit
masks the sensitivity sweep replays (`value/hits_store.py`, beside each chunk).

Who is in the scene: usable defenders as measured; every other defending outfield player on the
pitch (outside the pose radius, no pose, or pose not usable) as a canonical body at their tracked
position; the keeper (`players.is_gk`) as a point. Recompute arms of the sweep run this same stage
under config overrides and their own `--stage` name; two are applied here because `pose_clean`
cannot express them: `pose.ground_anchor: none` adds the stored ground offset back, and
`value.joint_jitter: p90` moves every joint by its own provider error.

Needs `scripts.clean_pose`.
"""

import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.geometry.capsules import player_heights, radius_scale, usable_mask
from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import goal_grid
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import KP_ID
from bodyshadow.io.schemas import DeltaV
from bodyshadow.io.stream import SequenceFrame, iter_by_sequence
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.value.aim import placement
from bodyshadow.value.counterfactual import counterfactual_frame
from bodyshadow.value.hits_store import ChunkBuilder, store_path, write_chunk
from bodyshadow.value.shot_value import location_base

app = typer.Typer(add_completion=False)
SECTIONS = ("data", "stream", "pose", "anthropometry", "geometry", "pitch", "value")
STAGE = "delta_v"
MAXWELL_P90_SIGMAS = 2.5003  # 90th percentile of |N(0, s^2 I_3)| is 2.5003 s
CM_PER_M = 100.0
DELTA_V_DTYPES = {n: c.dtype.type for n, c in DeltaV.to_schema().columns.items()}


def jitter(kp: np.ndarray, err_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Move each joint by a 3D Gaussian offset whose radius has its p90 at the joint's error."""
    sigma = np.nan_to_num(err_m / MAXWELL_P90_SIGMAS)[..., None]
    return (kp + rng.normal(size=kp.shape) * sigma).astype(np.float32)


def ground_offsets(sf: SequenceFrame, cfg: Config) -> np.ndarray:
    """`(F, P)` metres Phase 2 subtracted from `z` (0 where unknown), to undo anchoring."""
    out = np.zeros((sf.frames.size, sf.player_ids.size), np.float32)
    if sf.player_ids.size == 0:
        return out
    rows = (
        scan(cfg.paths.derived_root, "pose_clean", [sf.match_id])
        .filter(
            pl.col("frame").is_in(sf.frames.tolist())
            & pl.col("player_id").is_in(sf.player_ids.tolist())
            & (pl.col("kp") == KP_ID["midHip"])
        )
        .select("frame", "player_id", "ground_offset_cm")
        .collect()
    )
    fi = np.searchsorted(sf.frames, rows["frame"].to_numpy())
    pi = np.searchsorted(sf.player_ids, rows["player_id"].to_numpy())
    off = rows["ground_offset_cm"].cast(pl.Float32).fill_null(0.0).to_numpy() / CM_PER_M
    out[fi, pi] = off
    return out


def sequence_rows(
    sf: SequenceFrame, ctx: dict, cfg: Config, rng: np.random.Generator, builder: ChunkBuilder
) -> pl.DataFrame | None:
    """One `delta_v` row per usable defender per shooting-zone frame of the sequence."""
    goal, grid, m = ctx["goal"], ctx["grid"], ctx["m"]
    gk, outfield = ctx["gk_ids"], ctx["outfield_of"][sf.defending_team_id]
    ground_z = cfg.geometry.ball_z_mode == "ground"
    undo_anchor = cfg.pose.ground_anchor == "none"
    anchor = str(cfg.anthropometry.canonical_stance.anchor)
    if anchor not in ("tracked", "pelvis"):
        raise ValueError(f"canonical_stance.anchor must be tracked|pelvis, got {anchor!r}")
    if cfg.pose.ground_anchor not in ("rolling", "none"):
        raise ValueError("pose_clean is anchored with 'rolling'; only 'none' can be undone here")
    offsets = ground_offsets(sf, cfg) if undo_anchor else None
    by_frame = {
        int(k[0]): g
        for k, g in sf.tracking.filter(pl.col("team_id") == sf.defending_team_id)
        .partition_by("frame", as_dict=True)
        .items()
    }
    heights, scale = ctx["heights"](sf.player_ids), ctx["scale"](sf.player_ids)
    pose_gk = np.isin(sf.player_ids, gk)
    rows: list[pl.DataFrame] = []

    for f, frame in enumerate(sf.frames):
        ball = sf.ball[f].copy()
        if not np.isfinite(ball).all():
            continue
        if ground_z:
            ball[2] = np.float32(cfg.geometry.ball_height_fallback_m)
        base = location_base(ball, goal, cfg.value)
        if base <= 0:
            continue
        kp_all = sf.pose[f]
        if offsets is not None:
            kp_all = kp_all.copy()
            kp_all[..., 2] += offsets[f][:, None]
        if cfg.value.joint_jitter == "p90":
            kp_all = jitter(kp_all, sf.err[f], rng)
        has = np.isfinite(kp_all[..., 0]).any(axis=1)
        ok = has & ~pose_gk
        if sf.usable is not None:
            ok &= sf.usable[f]
        if ok.any():
            ok[ok] &= usable_mask(kp_all[ok], sf.kp_names, cfg)
        meas = np.flatnonzero(ok)

        tr = by_frame.get(int(frame))
        pos = {}
        keeper = None
        if tr is not None:
            for pid, x, y in tr.select("player_id", "x_m", "y_m").iter_rows():
                if pid in gk:
                    keeper = np.array([x, y], np.float32)
                elif pid in outfield:
                    pos[int(pid)] = (x, y)
        ids = sf.player_ids[meas]
        hip = sf.kp_names.index("midHip")
        pelvis = anchor == "pelvis"
        xy = np.array(
            [
                tuple(kp_all[d, hip, :2]) if pelvis else pos.get(int(p), tuple(kp_all[d, hip, :2]))
                for p, d in zip(ids, meas, strict=True)
            ],
            np.float32,
        ).reshape(-1, 2)
        fillers = np.array(
            [v for p, v in pos.items() if p not in set(ids.tolist())], np.float32
        ).reshape(-1, 2)

        res = counterfactual_frame(
            ball, kp_all[meas], sf.kp_names, xy, scale[meas], heights[meas], fillers, keeper,
            goal, grid, m, cfg, base=base,
        )  # fmt: skip
        builder.add_frame(frame, ball, keeper, res.c, ids, res.H, res.G, res.Gs,
                          ~res.culled & ~res.contact)  # fmt: skip
        if meas.size == 0:
            continue
        n = meas.size

        def col(name: str, v: np.ndarray) -> pl.Series:
            return pl.Series(name, np.asarray(v, np.float32)).fill_nan(None)

        rows.append(
            pl.DataFrame(
                [
                    pl.Series("match_id", np.full(n, sf.match_id, np.int32)),
                    pl.Series("frame", np.full(n, frame, np.int32)),
                    pl.Series("player_id", ids.astype(np.int32)),
                    pl.Series("base", np.full(n, res.base, np.float32)),
                    pl.Series("V_meas", np.full(n, res.V_meas, np.float32)),
                    col("V_cf", res.V_cf),
                    col("dV", res.dV),
                    col("dV_size", res.dV_size),
                    col("dV_posture", res.dV_posture),
                    col("dOmega_q", res.dOmega_q),
                    col("dOmega_sr", res.dOmega_sr),
                    pl.Series("culled", res.culled),
                    pl.Series("keeper_found", np.full(n, res.keeper_found)),
                ]
            )  # fmt: skip
        )
    return pl.concat(rows) if rows else None


def match_context(cfg: Config, match_id: int) -> dict:
    meta = scan(cfg.paths.parquet_root, "match_meta", [match_id]).collect()
    goal = GoalFrame.canonical(cfg, float(meta["pitch_length_m"][0]))
    grid = goal_grid(goal, int(cfg.geometry.goal_grid.nx), int(cfg.geometry.goal_grid.nz))
    players = scan(cfg.paths.parquet_root, "players", [match_id]).collect()
    medians = scan(cfg.paths.derived_root, "player_bone_medians", [match_id]).collect()
    outfield_of = {
        int(t): set(g.filter(~pl.col("is_gk"))["player_id"].to_list())
        for (t,), g in players.partition_by("team_id", as_dict=True).items()
    }
    return {
        "goal": goal,
        "grid": grid,
        "m": placement(grid, cfg.geometry.aim_prior),
        "gk_ids": set(players.filter(pl.col("is_gk"))["player_id"].to_list()),
        "outfield_of": outfield_of,
        "heights": lambda ids: player_heights(medians, ids, cfg),
        "scale": lambda ids: radius_scale(medians, ids, cfg),
    }


def run_match(cfg: Config, match_id: int, stage: str = STAGE) -> dict:
    root = cfg.paths.derived_root
    if not ck.chunk_path(root, "pose_clean", match_id, 0).parent.exists():
        raise FileNotFoundError(f"pose_clean for {match_id} missing: run scripts.clean_pose first")
    ctx = match_context(cfg, match_id)
    t0 = time.perf_counter()
    computed = rows_written = frames = 0

    def done(m: int, s: int) -> bool:
        return ck.chunk_done(ck.chunk_path(root, stage, m, s))

    for sf in iter_by_sequence(cfg, match_id, skip=done, table="pose_clean"):
        seed = (int(cfg.value.seed), int(cfg.value.jitter_draw), match_id, sf.sequence_id)
        rng = np.random.default_rng(seed)
        builder = ChunkBuilder(match_id, sf.sequence_id, ctx["grid"].n_cells)
        rows = sequence_rows(sf, ctx, cfg, rng, builder)
        chunk = builder.build()
        frames += chunk.frames.size
        if chunk.frames.size:
            write_chunk(chunk, store_path(root, stage, match_id, sf.sequence_id))
        if rows is None:  # an empty chunk still marks the sequence done
            rows = pl.DataFrame(schema=DELTA_V_DTYPES)
        ck.write_chunk(rows, ck.chunk_path(root, stage, match_id, sf.sequence_id), DeltaV)
        rows_written += rows.height
        computed += 1
    seconds = time.perf_counter() - t0
    return {
        "match_id": match_id,
        "output_stage": stage,
        "sequences_computed": computed,
        "shooting_zone_frames": frames,
        "rows_written": rows_written,
        "seconds": round(seconds, 1),
    }


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    stage: Annotated[str, typer.Option(help="Output stage name (sweep arms use their own).")] = (
        STAGE
    ),
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, stage, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else [int(m) for m in cfg.data.pose_match_ids]
    for mid in ids:
        log_stage(log_dir, "compute_xgppos", "done", **run_match(cfg, mid, stage))
    total = scan(root, stage).select(pl.len()).collect().item()
    ck.mark_stage_success(root, stage, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
