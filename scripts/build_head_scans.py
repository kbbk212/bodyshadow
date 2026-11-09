"""Head scans before each opponent pass, on the pose matches (phase 7h).

    uv run python -m scripts.build_head_scans --config configs/paths.yaml [--force]

For each kept pass (7f's filters and release) and each on-pitch outfield defender within
`scanning.max_dist_ball_m` of the ball: scans in the 4 s before release and the controls (`pose/head.py`).
Raw 25 fps pose, unsmoothed. Writes `head_scans` (one file per match) and the funnel to `outputs/phase7h/funnel/`.
"""

import json
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import JOINTS
from bodyshadow.io.schemas import BALL_ID, HeadScans
from bodyshadow.io.stream import keep_on_pitch, on_pitch, on_pitch_lazy
from bodyshadow.pose import head
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import intercept
from bodyshadow.shadow.passes import extract_passes

app = typer.Typer(add_completion=False)
STAGE = "head_scans"
SECTIONS = ("data", "stream", "pose", "passblock", "engage", "scanning")
HEAD_JOINTS = ("nose", "lEar", "rEar")
BODY_JOINTS = ("neck", "lShoulder", "rShoulder")


def outfield_roster(cfg: Config, mid: int) -> pl.DataFrame:
    return (
        scan(cfg.paths.parquet_root, "players", [mid])
        .select(
            "player_id",
            "team_id",
            pl.col("is_gk").fill_null(False),
            pl.col("position_group").cast(pl.String),
        )
        .filter(~pl.col("is_gk"))
        .collect()
    )


def _dense(frames: np.ndarray, xy: np.ndarray, start: int, n: int) -> np.ndarray:
    arr = np.full((n, 2), np.nan)
    lo, hi = np.searchsorted(frames, start), np.searchsorted(frames, start + n)
    arr[frames[lo:hi] - start] = xy[lo:hi]
    return arr


class HeadTracks:
    """Raw 25 fps head and shoulder joints plus player and ball positions, on-pitch outfield players only."""

    def __init__(self, cfg: Config, mid: int, outfield: list[int]):
        names = (*HEAD_JOINTS, *BODY_JOINTS)
        ids = {JOINTS.index(n): n for n in names}
        frame = pl.col("pose_frame") * 2 // 5
        rows = (
            scan(cfg.paths.parquet_root, "pose", [mid])
            .filter(pl.col("kp").is_in(list(ids)) & pl.col("player_id").is_in(outfield))
            .join(on_pitch_lazy(cfg, mid), on="player_id", how="inner")
            .filter(frame.is_between(pl.col("first_frame"), pl.col("last_frame")))
            .select("pose_frame", "player_id", "kp", "x_cm", "y_cm", "p90_err_mm")
            .collect(engine="streaming")
        )
        limit = int(cfg.pose.max_joint_err_cm) * 10
        head_ids = [JOINTS.index(n) for n in HEAD_JOINTS]
        self.err = {
            ids[int(k)]: float(v)
            for k, v in rows.filter(pl.col("kp").is_in(head_ids))
            .group_by("kp")
            .agg(pl.col("p90_err_mm").median())
            .iter_rows()
        }
        rows = rows.filter(pl.col("p90_err_mm").is_null() | (pl.col("p90_err_mm") <= limit))
        self.joints: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        for (p, k), g in rows.sort("pose_frame").group_by(["player_id", "kp"], maintain_order=True):
            self.joints[(int(p), ids[int(k)])] = (
                g["pose_frame"].to_numpy(),
                g.select("x_cm", "y_cm").to_numpy().astype(np.float64) / 100.0,
            )
        pos = (
            keep_on_pitch(
                scan(cfg.paths.parquet_root, "pose_tracking", [mid]).filter(
                    pl.col("player_id").is_in([*outfield, BALL_ID])
                    & pl.col("x_cm").is_not_null()
                    & pl.col("y_cm").is_not_null()
                ),
                cfg,
                mid,
            )
            .select("pose_frame", "player_id", "x_cm", "y_cm", "has_joints")
            .collect(engine="streaming")
        )
        self.joint_frames = pos.filter(pl.col("has_joints") & (pl.col("player_id") != BALL_ID)).height  # fmt: skip
        self.pos: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for (p,), g in pos.sort("pose_frame").group_by(["player_id"], maintain_order=True):
            self.pos[int(p)] = (
                g["pose_frame"].to_numpy(),
                g.select("x_cm", "y_cm").to_numpy().astype(np.float64) / 100.0,
            )

    def position(self, player: int, frame: int) -> np.ndarray | None:
        hit = self.pos.get(player)
        if hit is None:
            return None
        f, xy = hit
        i = int(np.searchsorted(f, frame))
        return xy[i] if i < f.size and f[i] == frame else None

    def ball(self, start: int, n: int) -> np.ndarray:
        f, xy = self.pos[BALL_ID]
        return _dense(f, xy, start, n)

    def window(self, player: int, start: int, n: int) -> dict[str, np.ndarray] | None:
        out = {}
        for name in (*HEAD_JOINTS, *BODY_JOINTS):
            hit = self.joints.get((player, name))
            out[name] = np.full((n, 2), np.nan) if hit is None else _dense(*hit, start, n)
        return out


def frame_stats(cfg: Config, mid: int) -> tuple[pl.DataFrame, dict]:
    """Per head-valid player-frame: frame-to-frame yaw change, stillness, method agreement (§3)."""
    roster = outfield_roster(cfg, mid)
    tracks = HeadTracks(cfg, mid, roster["player_id"].to_list())
    fps = int(cfg.data.pose_fps)
    parts = []
    valid = 0
    for p in roster["player_id"].to_list():
        hits = [tracks.joints.get((p, n)) for n in HEAD_JOINTS]
        if any(h is None for h in hits) or p not in tracks.pos:
            continue
        common = hits[0][0]
        for h in hits[1:]:
            common = np.intersect1d(common, h[0], assume_unique=True)
        if common.size < 2:
            continue
        nose, l_ear, r_ear = (h[1][np.searchsorted(h[0], common)] for h in hits)
        a, b = head.yaw_nose(nose, l_ear, r_ear), head.yaw_ears(nose, l_ear, r_ear)
        valid += common.size
        d = np.full(common.size, np.nan)
        step = np.flatnonzero(np.diff(common) == 1) + 1
        d[step] = np.abs(head.wrap_deg(a[step] - a[step - 1]))
        pf, pxy = tracks.pos[p]
        i0, i1 = np.searchsorted(pf, common - 2), np.searchsorted(pf, common + 2)
        ok = (i0 < pf.size) & (i1 < pf.size)
        ok[ok] &= (pf[i0[ok]] == common[ok] - 2) & (pf[i1[ok]] == common[ok] + 2)
        speed = np.full(common.size, np.nan)
        speed[ok] = np.linalg.norm(pxy[i1[ok]] - pxy[i0[ok]], axis=1) / (4.0 / fps)
        parts.append(
            pl.DataFrame(
                {
                    "dyaw": d,
                    "speed": speed,
                    "agree": np.abs(head.wrap_deg(a - b)),
                    "toward_plus_y": a > 0,
                    "player_id": np.full(common.size, p, dtype=np.int32),
                    "match_id": np.full(common.size, mid, dtype=np.int32),
                }
            )
        )
    stats = {"valid_head_frames": valid, "joint_frames": tracks.joint_frames, "median_p90_err_mm": tracks.err}  # fmt: skip
    return pl.concat(parts).with_columns(pl.col("dyaw", "speed", "agree").cast(pl.Float32)), stats


def measures(w: dict, ball: np.ndarray, cfg: Config, min_share: float) -> dict | None:
    """The moment's measures over one window; None when too few frames have a head and a ball."""
    s = cfg.scanning
    fps = int(cfg.data.pose_fps)
    yaw = head.yaw_nose(w["nose"], w["lEar"], w["rEar"])
    mid = head.ear_midpoint(w["lEar"], w["rEar"])
    x = head.angle_to(yaw, mid, ball)
    good = np.isfinite(x)
    share = float(good.mean())
    if share < min_share:
        return None
    swing, back = float(s.scan_min_swing_deg), float(s.scan_max_return_s)
    torso = head.yaw_torso(w["lShoulder"], w["rShoulder"], w["nose"], w["neck"])
    tx = head.angle_to(torso, mid, ball)
    has_torso = float(np.isfinite(tx).mean()) >= min_share
    low, high = s.swing_arms_deg
    return {
        "head_share": share,
        "scans": head.count_swings(x, fps, swing, back),
        "scans_low": head.count_swings(x, fps, float(low), back),
        "scans_high": head.count_swings(x, fps, float(high), back),
        "off_ball_share": float((x[good] > float(s.off_ball_deg)).mean()),
        "angle_head": float(np.median(x[good])),
        "torso_swings": head.count_swings(tx, fps, swing, back) if has_torso else None,
        "neck_swings": head.count_swings(np.abs(head.wrap_deg(yaw - torso)), fps, swing, back) if has_torso else None,
        "angle_torso": float(np.nanmedian(tx)) if has_torso else None,
    }  # fmt: skip


def build_match(cfg: Config, mid: int) -> tuple[pl.DataFrame, dict]:
    s, pq, root = cfg.scanning, cfg.paths.parquet_root, cfg.paths.derived_root
    pose_fps = int(cfg.data.pose_fps)
    n = int(round(float(s.window_s) * pose_fps))
    ev = scan(pq, "events", [mid]).collect()
    passes, _ = extract_passes(ev, scan(pq, "phases", [mid]).collect(), cfg)
    track = (
        scan(pq, "tracking", [mid])
        .select("period", "frame", "player_id", "x_cm", "y_cm", "is_detected")
        .collect()
    )
    ball = scan(pq, "ball", [mid]).select("frame", "x_cm", "y_cm", "z_cm").collect()
    rel = intercept.release_frames(passes, ball, track, int(cfg.engage.intercept.release_window_frames))  # fmt: skip
    passes = passes.join(rel, on="pass_id", how="inner")
    fr = intercept.Frames(
        ball,
        track.filter(
            pl.col("frame").is_in(
                sorted({f + d for f in passes["release"].to_list() for d in range(-2, 3)})
            )
        ),
    )
    del track
    roster = outfield_roster(cfg, mid)
    defenders = {
        int(t): [(int(p), g) for p, tt, _, g in roster.iter_rows() if tt == t]
        for t in roster["team_id"].unique().to_list()
    }
    windows = {int(p): (int(a), int(b)) for p, a, b in on_pitch(cfg, mid).iter_rows()}
    labels = scan(root, "frame_labels", [mid]).select("frame", "possession_id").collect()
    poss = {int(f): (-1 if p is None else int(p)) for f, p in labels.iter_rows()}
    tracks = HeadTracks(cfg, mid, roster["player_id"].to_list())
    max_dist, share = float(s.max_dist_ball_m), float(s.min_pose_share)
    funnel = dict.fromkeys(
        ("passes", "geometry_drop", "defender_frames", "not_on_pitch", "no_position", "too_far", "no_head", "moments", "with_early", "with_torso"), 0
    )  # fmt: skip
    rows = []
    for p in passes.iter_rows(named=True):
        funnel["passes"] += 1
        if intercept.pass_geometry(p, fr, cfg)["reason"] is not None:
            funnel["geometry_drop"] += 1
            continue
        f0 = int(p["release"])
        rf = int(round(f0 * pose_fps / int(cfg.data.tracking_fps)))
        ball_xy = tracks.position(BALL_ID, rf)
        team = int(p["team_id"])
        for t, squad in defenders.items():
            if t == team:
                continue
            for dfd, group in squad:
                funnel["defender_frames"] += 1
                span = windows.get(dfd)
                if span is None or not span[0] <= f0 <= span[1]:
                    funnel["not_on_pitch"] += 1
                    continue
                xy = tracks.position(dfd, rf)
                if xy is None or ball_xy is None:
                    funnel["no_position"] += 1
                    continue
                dist = float(np.linalg.norm(xy - ball_xy))
                if dist > max_dist:
                    funnel["too_far"] += 1
                    continue
                start = rf - n
                m = measures(
                    tracks.window(dfd, start, n + 1), tracks.ball(start, n + 1), cfg, share
                )
                if m is None:
                    funnel["no_head"] += 1
                    continue
                early = measures(tracks.window(dfd, start - n, n + 1), tracks.ball(start - n, n + 1), cfg, share)  # fmt: skip
                funnel["moments"] += 1
                funnel["with_early"] += early is not None
                funnel["with_torso"] += m["torso_swings"] is not None
                rows.append({"event_id": p["pass_id"], "player_id": dfd, "team_id": t, "frame": f0, "possession_id": poss.get(f0, -1),
                             "position_group": group, "dist_ball_m": dist, "scans_early": None if early is None else early["scans"], **m})  # fmt: skip
    schema = {
        "event_id": pl.String, "player_id": pl.Int32, "team_id": pl.Int32, "frame": pl.Int32, "possession_id": pl.Int32, "position_group": pl.String, "dist_ball_m": pl.Float32,
        "scans_early": pl.Int16, "head_share": pl.Float32, "scans": pl.Int16, "scans_low": pl.Int16, "scans_high": pl.Int16, "off_ball_share": pl.Float32, "angle_head": pl.Float32,
        "torso_swings": pl.Int16, "neck_swings": pl.Int16, "angle_torso": pl.Float32,
    }  # fmt: skip
    df = pl.DataFrame(rows, schema=schema).with_columns(
        pl.lit(mid, pl.Int32).alias("match_id"), pl.col("position_group").cast(pl.Categorical)
    )
    return df.select(list(HeadScans.to_schema().columns)), funnel


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else list(cfg.data.pose_match_ids)
    total = 0
    for mid in ids:
        path = ck.match_path(root, STAGE, mid)
        if ck.chunk_done(path):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"head_scans {mid}")
        t0 = time.perf_counter()
        df, funnel = build_match(cfg, mid)
        ck.write_chunk(df, path, HeadScans)
        total += df.height
        fp = cfg.paths.outputs_root / "phase7h" / "funnel" / f"match_id={mid}.json"
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(funnel, indent=1), encoding="utf-8")
        log_stage(log_dir, "build_head_scans", "match", match_id=mid, seconds=round(time.perf_counter() - t0, 1), **funnel)  # fmt: skip
    if not match_id:
        ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
