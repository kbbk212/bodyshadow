"""Reaction latencies for every match (phase 7g).

    uv run python -m scripts.build_reactions --config configs/paths.yaml [--force]

For each kept pass (7f's filters, release and intended path) and each outfield defender detected through
the window and within `reaction.max_dist_m` of the path end: the 2D latency and its arms, the pre-pass placebo,
and on the pose matches the 3D latency (`shadow/reaction.py`). Writes `reactions` (one file per match) and the
funnel to `outputs/phase7g/funnel/`. Positions stay in the raw frame: distances and directions need no flip.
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
from bodyshadow.io.schemas import Reactions
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import intercept, reaction
from bodyshadow.shadow.behaviours import TrackArrays
from bodyshadow.shadow.passes import extract_passes
from bodyshadow.surrogate.kinematics import kinematics
from scripts.build_cover_shadow import all_match_ids

app = typer.Typer(add_completion=False)
STAGE = "reactions"
SECTIONS = ("data", "stream", "surrogate", "passblock", "engage", "reaction")
POSE_JOINTS = ("midHip", "lHip", "rHip", "lShoulder", "rShoulder", "neck", "nose")


class PoseTracks:
    """Raw 25 fps joints of one match, by (player, joint), sorted by pose frame."""

    def __init__(self, cfg: Config, mid: int):
        ids = {JOINTS.index(n): n for n in POSE_JOINTS}
        rows = (
            scan(cfg.paths.parquet_root, "pose", [mid])
            .filter(pl.col("kp").is_in(list(ids)))
            .select(
                "pose_frame",
                "player_id",
                "kp",
                pl.col("x_cm").cast(pl.Float32) / 100.0,
                pl.col("y_cm").cast(pl.Float32) / 100.0,
            )
            .collect(engine="streaming")
        )
        self.t: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        for (p, k), g in rows.sort("pose_frame").group_by(["player_id", "kp"], maintain_order=True):
            self.t[(int(p), ids[int(k)])] = (
                g["pose_frame"].to_numpy(),
                g.select("x_cm", "y_cm").to_numpy(),
            )

    def window(self, player: int, start: int, n: int) -> dict[str, np.ndarray] | None:
        out = {}
        for name in POSE_JOINTS:
            hit = self.t.get((player, name))
            if hit is None:
                return None
            f, xy = hit
            arr = np.full((n, 2), np.nan)
            lo, hi = np.searchsorted(f, start), np.searchsorted(f, start + n)
            arr[f[lo:hi] - start] = xy[lo:hi]
            out[name] = arr
        return out


def build_match(cfg: Config, mid: int) -> tuple[pl.DataFrame, dict]:
    r, pq, root = cfg.reaction, cfg.paths.parquet_root, cfg.paths.derived_root
    fps = int(cfg.data.tracking_fps)
    k = int(round(float(r.window_s) * fps))
    hold = int(round(float(r.hold_s) * fps))
    ev = scan(pq, "events", [mid]).collect()
    passes, _ = extract_passes(ev, scan(pq, "phases", [mid]).collect(), cfg)
    track = (
        scan(pq, "tracking", [mid])
        .select("period", "frame", "player_id", "x_cm", "y_cm", "is_detected")
        .collect()
    )
    ball = scan(pq, "ball", [mid]).select("frame", "x_cm", "y_cm", "z_cm").collect()
    rel = intercept.release_frames(
        passes, ball, track, int(cfg.engage.intercept.release_window_frames)
    )
    passes = passes.join(rel, on="pass_id", how="inner")
    pos = track.select(
        "period",
        "frame",
        "player_id",
        (pl.col("x_cm").cast(pl.Float32) / 100.0).alias("x"),
        (pl.col("y_cm").cast(pl.Float32) / 100.0).alias("y"),
        "is_detected",
    )
    kin = kinematics(pos, fps, cfg.surrogate).select(
        "frame", "player_id", "x", "y", "vx", "vy", "speed", "is_detected"
    )
    ta = TrackArrays(kin)
    speed = {
        (int(f), int(p)): s for f, p, s in kin.select("frame", "player_id", "speed").iter_rows()
    }
    fr = intercept.Frames(
        ball,
        track.filter(
            pl.col("frame").is_in(
                sorted({f + d for f in passes["release"].to_list() for d in range(-2, 3)})
            )
        ),
    )
    roster = (
        scan(pq, "players", [mid])
        .select(
            "player_id",
            "team_id",
            pl.col("is_gk").fill_null(False),
            pl.col("position_group").cast(pl.String),
        )
        .collect()
    )
    defenders = {
        int(t): [(int(p), g) for p, tt, gk, g in roster.iter_rows() if tt == t and not gk]
        for t in roster["team_id"].unique().to_list()
    }
    labels = scan(root, "frame_labels", [mid]).select("frame", "possession_id").collect()
    poss = {int(f): (-1 if p is None else int(p)) for f, p in labels.iter_rows()}
    pose = PoseTracks(cfg, mid) if mid in cfg.data.pose_match_ids else None
    pose_fps = int(cfg.data.pose_fps)
    n3d = int(round(float(r.window_s) * pose_fps)) + 1
    dt = 1.0 / fps
    dv, low, high = float(r.dv_mps), float(r.dv_arms_mps[0]), float(r.dv_arms_mps[1])
    funnel = dict.fromkeys(
        (
            "passes",
            "geometry_drop",
            "defender_frames",
            "not_on_pitch",
            "too_far",
            "undetected",
            "moments",
            "with_placebo",
            "with_3d",
        ),
        0,
    )
    rows = []
    for p in passes.iter_rows(named=True):
        funnel["passes"] += 1
        geom = intercept.pass_geometry(p, fr, cfg)
        if geom["reason"] is not None:
            funnel["geometry_drop"] += 1
            continue
        f0 = int(p["release"])
        i0 = f0 - ta.first
        end = np.asarray(geom["end"], dtype=np.float64)
        future = fr.ball.get(f0 + int(round(float(r.ball_arm_s) * fps)))
        others = [t for t in defenders if t != int(p["team_id"])]
        for dfd, group in defenders.get(others[0], []) if others else []:
            funnel["defender_frames"] += 1
            d = ta.p.get(dfd)
            xy = ta.at(dfd, f0)
            if d is None or xy is None or i0 < 0 or i0 + k >= ta.n:
                funnel["not_on_pitch"] += 1
                continue
            here = np.array(xy, dtype=np.float64)
            to_end = end - here
            dist = float(np.linalg.norm(to_end))
            if dist > float(r.max_dist_m):
                funnel["too_far"] += 1
                continue
            if not d["det"][i0 : i0 + k + 1].all():
                funnel["undetected"] += 1
                continue
            if dist == 0:
                continue
            u = to_end / dist
            vx, vy = d["vx"][i0 : i0 + k + 1], d["vy"][i0 : i0 + k + 1]
            along = vx * u[0] + vy * u[1]
            lat, cen = reaction.onset_latency(along, dt, dv, hold)
            lat_low, _ = reaction.onset_latency(along, dt, low, hold)
            lat_high, _ = reaction.onset_latency(along, dt, high, hold)
            lat_ball = None
            if future is not None:
                to_ball = np.array(future[:2], dtype=np.float64) - here
                n = float(np.linalg.norm(to_ball))
                if n > 0:
                    lat_ball, _ = reaction.onset_latency(
                        vx * to_ball[0] / n + vy * to_ball[1] / n, dt, dv, hold
                    )
            lat_pre, cen_pre = None, None
            j0 = i0 - k
            early = ta.at(dfd, f0 - k)
            if j0 >= 0 and early is not None and d["det"][j0 : i0 + 1].all():
                t = end - np.array(early, dtype=np.float64)
                n = float(np.linalg.norm(t))
                if n > 0:
                    lat_pre, cen_pre = reaction.onset_latency(
                        d["vx"][j0 : i0 + 1] * t[0] / n + d["vy"][j0 : i0 + 1] * t[1] / n,
                        dt,
                        dv,
                        hold,
                    )
                    funnel["with_placebo"] += 1
            lat3, cen3 = None, None
            if pose is not None:
                w = pose.window(dfd, int(round(f0 * pose_fps / fps)), n3d)
                if w is not None:
                    res = reaction.onset_3d(w, u, pose_fps, cfg)
                    if res is not None:
                        lat3, cen3 = res
                        funnel["with_3d"] += 1
            funnel["moments"] += 1
            rows.append(
                (
                    p["pass_id"],
                    dfd,
                    others[0],
                    f0,
                    poss.get(f0, -1),
                    group,
                    dist,
                    speed.get((f0, dfd)),
                    lat,
                    cen,
                    lat_low,
                    lat_high,
                    lat_ball,
                    lat_pre,
                    cen_pre,
                    lat3,
                    cen3,
                )
            )
    df = pl.DataFrame(
        rows,
        schema={"event_id": pl.String, "player_id": pl.Int32, "team_id": pl.Int32, "frame": pl.Int32, "possession_id": pl.Int32, "position_group": pl.String, "dist_target_m": pl.Float32, "speed": pl.Float32,
                "latency_s": pl.Float32, "censored": pl.Boolean, "latency_low_dv_s": pl.Float32, "latency_high_dv_s": pl.Float32, "latency_ball_s": pl.Float32, "latency_pre_s": pl.Float32, "censored_pre": pl.Boolean,
                "latency_3d_s": pl.Float32, "censored_3d": pl.Boolean},
        orient="row",
    ).with_columns(pl.lit(mid, pl.Int32).alias("match_id"), pl.col("position_group").cast(pl.Categorical), pl.col("speed").fill_nan(None))  # fmt: skip
    return df.select(list(Reactions.to_schema().columns)), funnel


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else all_match_ids(cfg)
    total = 0
    for mid in ids:
        path = ck.match_path(root, STAGE, mid)
        if ck.chunk_done(path):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"reactions {mid}")
        t0 = time.perf_counter()
        df, funnel = build_match(cfg, mid)
        ck.write_chunk(df, path, Reactions)
        total += df.height
        fp = cfg.paths.outputs_root / "phase7g" / "funnel" / f"match_id={mid}.json"
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(funnel, indent=1), encoding="utf-8")
        log_stage(
            log_dir,
            "build_reactions",
            "match",
            match_id=mid,
            seconds=round(time.perf_counter() - t0, 1),
            **funnel,
        )
    if not match_id:
        ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
