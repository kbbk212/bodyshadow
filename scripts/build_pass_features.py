"""Passes, defender features and the modelling table (phase 4a).

    uv run python -m scripts.build_pass_features --config configs/paths.yaml

For each pose match: extract passes, refine the release on the 25 fps pose ball, build the lane
from ball -> intended receiver, measure every defending outfield player's lane geometry (tracking
only) and body (pose), then pivot the nearest `passblock.defenders_per_pass` into one row per pass.

`--tracking-only` runs the same code for all 20 matches with the body step skipped: the baseline
columns for the optional phase 6 replication, and the league-wide funnel.

Writes `passes`, `pass_defender_features`, `pass_model_table` and the funnel rows.
"""

import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.geometry.capsules import radius_scale
from bodyshadow.io import coords
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import JOINTS
from bodyshadow.io.phases import uses_pose_geometry
from bodyshadow.io.schemas import BALL_ID, PassDefenderFeatures, Passes, PassModelTable
from bodyshadow.io.stream import keep_on_pitch
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.shadow import features as feat
from bodyshadow.shadow import passes as pz
from bodyshadow.shadow.lane import Lane, lane_features, pressure, select_slots

app = typer.Typer(add_completion=False)
SECTIONS = ("data", "stream", "pose", "anthropometry", "passblock", "pitch")
STAGES = ("passes", "pass_defender_features", "pass_model_table")
CM_PER_M = 100.0
VELOCITY_WINDOW_S = 0.2


def _positions(cfg: Config, match_id: int) -> tuple[pl.DataFrame, int]:
    """Player and ball positions on the 25 fps pose clock (raw orientation), in metres.

    Pose-file players not on the pitch at that frame are dropped (`stream.keep_on_pitch`, O11).
    """
    pq = cfg.paths.parquet_root
    if uses_pose_geometry(cfg, match_id):
        df = keep_on_pitch(scan(pq, "pose_tracking", [match_id]), cfg, match_id).select(
            "pose_frame", "period", "player_id", "x_cm", "y_cm", "z_cm"
        )
        fps = int(cfg.data.pose_fps)
    else:  # tracking-only matches: the 10 fps clock, expressed on the pose clock for one code path
        players = scan(pq, "tracking", [match_id]).select(
            (pl.col("frame") * 5 // 2).cast(pl.Int32).alias("pose_frame"),
            "period", "player_id", "x_cm", "y_cm",
            pl.lit(None, dtype=pl.Int16).alias("z_cm"),
        )  # fmt: skip
        ball = scan(pq, "ball", [match_id]).select(
            (pl.col("frame") * 5 // 2).cast(pl.Int32).alias("pose_frame"),
            "period", pl.lit(BALL_ID, dtype=pl.Int32).alias("player_id"), "x_cm", "y_cm", "z_cm",
        )  # fmt: skip
        df = pl.concat([players, ball], how="vertical")
        fps = int(cfg.data.tracking_fps)
    out = (
        df.with_columns(
            (pl.col("x_cm").cast(pl.Float32) / CM_PER_M).alias("x_m"),
            (pl.col("y_cm").cast(pl.Float32) / CM_PER_M).alias("y_m"),
            (pl.col("z_cm").cast(pl.Float32) / CM_PER_M).alias("z_m"),
        )
        .drop("x_cm", "y_cm", "z_cm")
        .collect()
        .sort("pose_frame", "player_id")
    )
    return out, fps


def _tracks(positions: pl.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """`{player_id: (pose_frames, xyz)}` built once per match — the per-pass loop only indexes."""
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for (pid,), rows in positions.sort("pose_frame").group_by("player_id", maintain_order=False):
        frames = rows["pose_frame"].to_numpy().astype(np.int32)
        xyz = np.stack([rows[c].to_numpy().astype(np.float32) for c in ("x_m", "y_m", "z_m")], 1)
        out[int(pid)] = (frames, xyz)
    return out


EMPTY_TRACK = (np.zeros(0, np.int32), np.zeros((0, 3), np.float32))


def _align(frames: np.ndarray, values: np.ndarray, onto: np.ndarray) -> np.ndarray:
    """`values` resampled onto the frames of `onto` (NaN where that frame is missing)."""
    out = np.full((onto.size, values.shape[1]), np.nan, dtype=np.float32)
    if frames.size == 0:
        return out
    idx = np.searchsorted(frames, onto)
    ok = (idx < frames.size) & (frames[np.clip(idx, 0, frames.size - 1)] == onto)
    out[ok] = values[idx[ok]]
    return out


def _at_frame(frames: np.ndarray, values: np.ndarray, frame: int) -> np.ndarray:
    i = np.searchsorted(frames, frame)
    if i >= frames.size or frames[i] != frame:
        return np.full(values.shape[1:], np.nan, dtype=np.float32)
    return values[i]


def _pose_frames_for(cfg: Config, frame_release: int) -> tuple[int, int, float]:
    """The two 5 Hz `pose_clean` frames bracketing the release, and the blend weight."""
    step = int(cfg.data.tracking_fps) // 5  # 5 Hz on the 10 fps clock: every second frame
    before = frame_release - frame_release % step
    return before, before + step, (frame_release - before) / step


def _clean_pose_at(
    clean: dict[int, tuple[np.ndarray, np.ndarray]], frame: int, player_ids: np.ndarray
) -> np.ndarray:
    """`(D, K, 3)` cleaned keypoints of `player_ids` at one 5 Hz frame, NaN where absent."""
    out = np.full((player_ids.size, len(JOINTS), 3), np.nan, dtype=np.float32)
    if frame not in clean:
        return out
    ids, kp = clean[frame]
    idx = np.searchsorted(ids, player_ids)
    ok = (idx < ids.size) & (ids[np.clip(idx, 0, ids.size - 1)] == player_ids)
    out[ok] = kp[idx[ok]]
    return out


def _clean_pose_index(cfg: Config, match_id: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """`pose_clean` as `{frame: (player_ids sorted, (P, K, 3) keypoints)}` — already normalised."""
    rows = (
        scan(cfg.paths.derived_root, "pose_clean", [match_id])
        .select("frame", "player_id", "kp", "x_cm", "y_cm", "z_cm")
        .collect()
    )
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for (frame,), chunk in rows.group_by("frame", maintain_order=False):
        ids = np.unique(chunk["player_id"].to_numpy()).astype(np.int32)
        pos = {int(p): i for i, p in enumerate(ids)}
        kp = np.full((ids.size, len(JOINTS), 3), np.nan, dtype=np.float32)
        di = np.array([pos[int(p)] for p in chunk["player_id"]])
        ki = chunk["kp"].to_numpy().astype(int)
        for axis, col in enumerate(("x_cm", "y_cm", "z_cm")):
            kp[di, ki, axis] = chunk[col].to_numpy() / CM_PER_M
        out[int(frame)] = (ids, kp)
    return out


def _velocity(frames: np.ndarray, xyz: np.ndarray, frame: int, fps: int) -> np.ndarray:
    """Central-difference velocity `(2,)` in m/s over +/- `VELOCITY_WINDOW_S`."""
    half = max(int(VELOCITY_WINDOW_S * fps), 1)
    lo = _at_frame(frames, xyz, frame - half)[:2]
    hi = _at_frame(frames, xyz, frame + half)[:2]
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        return np.full(2, np.nan, dtype=np.float32)
    return ((hi - lo) / (2 * half / fps)).astype(np.float32)


def build_match(cfg: Config, match_id: int, with_body: bool) -> dict:
    """Everything for one match: passes, per-defender features, model table, funnel counts."""
    pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
    pb = cfg.passblock
    k = int(pb.defenders_per_pass)
    events = scan(pq, "events", [match_id]).collect()
    phases = scan(pq, "phases", [match_id]).collect()
    players = scan(pq, "players", [match_id]).select("player_id", "team_id", "is_gk").collect()
    meta = scan(pq, "match_meta", [match_id]).collect()
    dirs = coords.raw_directions_from_table(meta)
    half_length = float(meta["pitch_length_m"][0]) / 2.0

    passes, funnel = pz.extract_passes(events, phases, cfg)
    positions, fps = _positions(cfg, match_id)
    tracks = _tracks(positions)
    ball_frames, ball_xyz = tracks.get(BALL_ID, EMPTY_TRACK)
    clean = _clean_pose_index(cfg, match_id) if with_body else {}
    medians = (
        scan(root, "player_bone_medians", [match_id]).collect() if with_body else pl.DataFrame()
    )
    outfield = players.filter(~pl.col("is_gk").fill_null(False))

    pass_rows, def_rows = [], []
    kept = {"release_and_receiver": 0, "pass_length": 0}
    for row in passes.iter_rows(named=True):
        sign = coords.attack_sign(dirs, int(row["period"]), int(row["team_id"]))
        passer_frames, passer_xyz = tracks.get(int(row["passer_id"]), EMPTY_TRACK)
        pose_release, refined = pz.refine_release_frame(
            int(row["frame_event"]),
            ball_frames,
            ball_xyz[:, :2],
            _align(passer_frames, passer_xyz[:, :2], ball_frames),
            int(pb.release_refine_pose_frames),
        )
        frame_release = int(round(pose_release / pz.POSE_PER_TRACKING))
        frame_release -= frame_release % 2  # the 5 Hz grid the pose tables live on

        ball_at = _at_frame(ball_frames, ball_xyz, pose_release)
        rcv_frames, rcv_xyz = tracks.get(int(row["receiver_id"]), EMPTY_TRACK)
        rcv_at = _at_frame(rcv_frames, rcv_xyz, pose_release)
        if not (np.isfinite(ball_at[:2]).all() and np.isfinite(rcv_at[:2]).all()):
            continue
        kept["release_and_receiver"] += 1

        ball_xy = (sign * ball_at[:2]).astype(np.float32)
        rcv_xy = (sign * rcv_at[:2]).astype(np.float32)
        length = float(np.linalg.norm(rcv_xy - ball_xy))
        if not (float(pb.min_pass_length_m) <= length <= float(pb.max_pass_length_m)):
            continue
        kept["pass_length"] += 1

        after = ball_xyz[np.searchsorted(ball_frames, pose_release) :]
        v_pass = pz.pass_speed(after[:, :2], fps)
        flight = pz.flight_window(after, length, v_pass, fps)
        height, height_source = pz.height_class(row["high_pass"], flight[:, 2], cfg)
        usable_speed = np.isfinite(v_pass) and v_pass > pz.MIN_V_PASS_MPS
        lane = Lane.between(ball_xy, rcv_xy, v_pass if usable_speed else np.nan)

        opponents = outfield.filter(pl.col("team_id") != row["team_id"])["player_id"].to_numpy()
        def_xy, def_v = [], []
        for pid in opponents:
            frames_p, xyz_p = tracks.get(int(pid), EMPTY_TRACK)
            def_xy.append(sign * _at_frame(frames_p, xyz_p, pose_release)[:2])
            def_v.append(sign * _velocity(frames_p, xyz_p, pose_release, fps))
        def_xy = np.stack(def_xy) if def_xy else np.zeros((0, 2), np.float32)
        def_v = np.stack(def_v) if def_v else np.zeros((0, 2), np.float32)
        present = np.isfinite(def_xy).all(axis=1)
        def_xy, def_v, opponents = def_xy[present], def_v[present], opponents[present]

        lf = lane_features(lane, def_xy, def_v, opponents, cfg)
        if with_body:
            before_f, after_f, weight = _pose_frames_for(cfg, frame_release)
            kp = feat.interpolate_pose(
                _clean_pose_at(clean, before_f, opponents),
                _clean_pose_at(clean, after_f, opponents),
                weight,
            )
            scale = radius_scale(medians, opponents, cfg) if medians.height else None
            band = pz.height_band(height, cfg)
            bf = feat.body_features(
                lane, kp, JOINTS, opponents, lf["side"].to_numpy(), band, cfg, scale=scale
            )
            lf = lf.join(bf, on="player_id", how="left")
        else:
            lf = lf.with_columns(
                pl.lit(None, dtype=pl.Float32).alias(c)
                for c in ("width_union_m", "width_extent_m", "width_full_m", "cos_phi", "sin_phi")
            ).with_columns(pl.lit(False).alias("body_usable"))

        slots = select_slots(lf, k)
        lf = (
            lf.join(slots.select("player_id", "slot", "padded"), on="player_id", how="left")
            .with_columns(pl.col("padded").fill_null(True))
            .filter(pl.col("in_lane") | pl.col("slot").is_not_null())
        )
        padded = slots.filter(pl.col("padded"))
        if padded.height:
            lf = pl.concat([lf, padded], how="diagonal_relaxed")

        lf = lf.with_columns(
            pl.lit(match_id, dtype=pl.Int32).alias("match_id"),
            pl.lit(row["pass_id"], dtype=pl.String).alias("pass_id"),
        )
        def_rows.append(lf)

        goal = np.array([half_length, 0.0], dtype=np.float32)
        to_goal = goal - ball_xy
        pass_rows.append(
            {
                "match_id": match_id,
                "pass_id": row["pass_id"],
                "possession_id": row["possession_id"],
                "period": row["period"],
                "frame_event": row["frame_event"],
                "frame_release": frame_release,
                "pose_frame_release": pose_release,
                "release_refined": refined,
                "passer_id": row["passer_id"],
                "team_id": row["team_id"],
                "receiver_id": row["receiver_id"],
                "completed": row["completed"],
                "outcome_raw": row["outcome_raw"],
                "high_pass": row["high_pass"],
                "height_class": height,
                "height_source": height_source,
                "phase_type": row["phase_type"],
                "length_m": length,
                "v_pass_mps": v_pass,
                "angle_to_goal": float(
                    np.arctan2(float(to_goal[1]), float(to_goal[0]))
                    - np.arctan2(float(lane.u[1]), float(lane.u[0]))
                ),
                "origin_x_m": float(ball_xy[0]),
                "origin_y_m": float(ball_xy[1]),
                "n_def_in_lane": int(
                    lf.filter(pl.col("perp_dist_m") < 2.0, pl.col("in_lane")).height
                ),
                "pressure_passer_m": pressure(def_xy, ball_xy),
                "pressure_receiver_m": pressure(def_xy, rcv_xy),
                "xpass_sc": row["xpass_sc"],
                "is_pass_reception_matched": row["is_pass_reception_matched"],
            }
        )
    funnel.counts.update(kept)
    return _write(cfg, match_id, pass_rows, def_rows, funnel, k)


def _write(cfg, match_id, pass_rows, def_rows, funnel, k) -> dict:
    root = cfg.paths.derived_root
    if not pass_rows:
        return {"match_id": match_id, "passes": 0, **funnel.counts}
    passes = pl.DataFrame(pass_rows)
    passes = passes.with_columns(
        pl.col("match_id").cast(pl.Int32),
        pl.col("possession_id").cast(pl.Int32),
        pl.col("period").cast(pl.Int8),
        pl.col(["frame_event", "frame_release", "pose_frame_release"]).cast(pl.Int32),
        pl.col(["passer_id", "team_id", "receiver_id"]).cast(pl.Int32),
        pl.col("completed").cast(pl.Int8),
        pl.col(["outcome_raw", "height_class", "height_source", "phase_type"]).cast(pl.Categorical),
        pl.col(
            [
                "length_m",
                "v_pass_mps",
                "angle_to_goal",
                "origin_x_m",
                "origin_y_m",
                "pressure_passer_m",
                "pressure_receiver_m",
                "xpass_sc",
            ]
        ).cast(pl.Float32),  # fmt: skip
        pl.col("n_def_in_lane").cast(pl.Int8),
    ).with_columns(
        pl.col(["v_pass_mps", "pressure_passer_m", "pressure_receiver_m"]).fill_nan(None)
    )

    per_def = pl.concat(def_rows, how="vertical_relaxed").select(
        "match_id", "pass_id", "player_id", "slot", "along", "perp_dist_m", "side", "t_ball_s",
        "t_def_s", "margin_s", "closing_mps", "in_lane", "width_union_m", "width_extent_m",
        "width_full_m", "cos_phi", "sin_phi", "body_usable", "padded",
    )  # fmt: skip
    per_def = per_def.with_columns(
        pl.col("slot").cast(pl.Int8), pl.col("side").cast(pl.Int8)
    ).unique(subset=["match_id", "pass_id", "player_id"], keep="first")

    slotted = per_def.filter(pl.col("slot").is_not_null()).with_columns(feat.gaps(cfg))
    model = feat.assemble_model_table(passes, slotted, cfg)
    missing = [
        feat.slot_name(c, j)
        for j in range(k)
        for c in feat.SLOT_COLUMNS
        if feat.slot_name(c, j) not in model.columns
    ]
    if missing:
        raise ValueError(f"model table is missing slot columns {missing}")

    ck.write_chunk(passes, ck.match_path(root, "passes", match_id), Passes)
    ck.write_chunk(
        per_def, ck.match_path(root, "pass_defender_features", match_id), PassDefenderFeatures
    )
    ck.write_chunk(model, ck.match_path(root, "pass_model_table", match_id), PassModelTable)
    return {
        "match_id": match_id,
        "passes": passes.height,
        "defender_rows": per_def.height,
        "body_ok": int(model["body_ok"].sum()),
        **funnel.counts,
    }


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    tracking_only: Annotated[
        bool, typer.Option(help="Skip the body step; run on every match, not only the pose ones.")
    ] = False,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    for stage in STAGES:
        ck.begin_stage(root, stage, cfg, force=force, sections=SECTIONS)
    if match_id:
        ids = list(match_id)
    elif tracking_only:
        ids = sorted(
            int(d.name.split("=")[1])
            for d in (cfg.paths.parquet_root / "events").glob("match_id=*")
        )
    else:
        ids = [int(m) for m in cfg.data.pose_match_ids]
    t0 = time.perf_counter()
    total = 0
    for mid in ids:
        summary = build_match(cfg, mid, with_body=not tracking_only)
        total += int(summary.get("passes", 0))
        log_stage(log_dir, "build_pass_features", "done", **summary)
    for stage in STAGES:
        ck.mark_stage_success(root, stage, total, cfg, sections=SECTIONS)
    seconds = round(time.perf_counter() - t0, 1)
    log_stage(log_dir, "build_pass_features", "all", passes=total, seconds=seconds)


if __name__ == "__main__":
    app()
