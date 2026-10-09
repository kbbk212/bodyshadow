"""The defender shadow tables (phase 7b): every lane every defender closes, at every possession.

    uv run python -m scripts.build_cover_shadow --config configs/paths.yaml

For each of the 20 matches: one instant per opponent `player_possession` (`shadow.instant`), a lane
from the ball to every outfield teammate of the carrier, every outfield defender on a lane, and
every defender on the pitch (the denominator). On the pose matches the lane defenders also get
their measured body width across the lane (ground band and full height), the 5a canonical body's
width, and `occlusion.projected_width_m` (for the habit calibration). Positions come from the same
source Phase 4a uses: the pose file's tracking on pose matches, the tracking file elsewhere.

Arms (§7.4 of the plan) write to their own stages and skip the bodies:
`--instant pass_moment|every_5hz` -> `cover_*_<instant>`, `--origin carrier` -> `cover_*_carrier`.

Writes `cover_lanes`, `cover_shadow`, `cover_exposure` (one file per match, skipped when done).
"""

import json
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
from bodyshadow.io.schemas import BALL_ID, CoverExposure, CoverLanes, CoverShadow
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import cover
from bodyshadow.shadow.features import interpolate_pose

app = typer.Typer(add_completion=False)
SECTIONS = ("data", "stream", "pose", "anthropometry", "passblock", "shadow")
TABLES = ("cover_lanes", "cover_shadow", "cover_exposure")
CM_PER_M = 100.0
STEP = cover.FIVE_HZ_STEP
LANE_COLS = (
    "receiver_id", "origin_is_carrier", "lane_m", "forward_m", "receiver_pressure_m",
    "receiver_detected", "chosen", "ends_in_pass",
)  # fmt: skip
WIDTH_COLS = ("width_measured_m", "width_full_m", "width_canonical_m", "projected_width_m")


def stage_names(instant: str, origin: str, cfg: Config) -> dict[str, str]:
    """`cover_lanes` etc. for the primary run; a suffix for an arm."""
    suffix = ""
    if instant != str(cfg.shadow.instant):
        suffix += f"_{instant}"
    if origin != "ball":
        suffix += f"_{origin}"
    return {t: t + suffix for t in TABLES}


def positions(cfg: Config, match_id: int, frames: list[int]) -> pl.DataFrame:
    """`frame, player_id, x_m, y_m, detected` (raw orientation) at `frames`; the ball is `BALL_ID`.

    Pose matches read the 25 fps pose-file tracking at `pose_frame = frame * 5 // 2` (exact for the
    even frames, 0.04 s early for odd ones): the geometry source Phase 4a uses (O3).
    """
    pq = cfg.paths.parquet_root
    keep = pl.DataFrame({"frame": frames}, schema={"frame": pl.Int32}).unique()
    if uses_pose_geometry(cfg, match_id):
        keep = keep.with_columns((pl.col("frame") * 5 // 2).cast(pl.Int32).alias("pose_frame"))
        df = (
            scan(pq, "pose_tracking", [match_id])
            .filter(pl.col("pose_frame").is_in(keep["pose_frame"].to_list()))
            .select("pose_frame", "player_id", "x_cm", "y_cm", "is_detected")
            .collect()
            .join(keep, on="pose_frame")
            .drop("pose_frame")
        )
    else:
        frame_list = keep["frame"].to_list()
        players = scan(pq, "tracking", [match_id]).filter(pl.col("frame").is_in(frame_list))
        ball = scan(pq, "ball", [match_id]).filter(pl.col("frame").is_in(frame_list))
        df = pl.concat(
            [
                players.select("frame", "player_id", "x_cm", "y_cm", "is_detected").collect(),
                ball.select(
                    "frame", pl.lit(BALL_ID, pl.Int32).alias("player_id"), "x_cm", "y_cm",
                    "is_detected",
                ).collect(),
            ],
            how="vertical",
        )  # fmt: skip
    return df.select(
        pl.col("frame").cast(pl.Int32),
        pl.col("player_id").cast(pl.Int32),
        (pl.col("x_cm").cast(pl.Float32) / CM_PER_M).alias("x_m"),
        (pl.col("y_cm").cast(pl.Float32) / CM_PER_M).alias("y_m"),
        pl.col("is_detected").alias("detected"),
    )


def on_pitch(cfg: Config, match_id: int) -> pl.DataFrame:
    """`player_id, first_frame, last_frame`: when each player is on the pitch.

    The tracking file lists only the 22 players on the pitch; the pose file lists the whole squad
    every frame, substitutes on the bench and players already replaced included, at made-up
    positions inside the pitch. Without this filter those would be phantom teammates (lanes) and
    phantom defenders. `players.start_s` cannot do it: it runs on a match clock while the frame
    clock restarts each half, and first-half stoppage time makes the conversion ambiguous.
    """
    return (
        scan(cfg.paths.parquet_root, "tracking", [match_id])
        .filter(pl.col("x_cm").is_not_null())
        .group_by("player_id")
        .agg(pl.col("frame").min().alias("first_frame"), pl.col("frame").max().alias("last_frame"))
        .collect()
    )


class Bodies:
    """Cleaned pose and its usability at the 5 Hz frames bracketing the instants (pose matches).

    `pose_clean` is normalised by the attacking team of the *sequence* that owns the frame
    (`pose_coverage.attack_sign`); an instant's carrier normally belongs to that team, but at a
    turnover it may not, so keypoints are put back to raw and re-normalised with the instant's sign.
    """

    def __init__(self, cfg: Config, match_id: int, frames: set[int]):
        root = cfg.paths.derived_root
        wanted = sorted(frames)
        rows = (
            scan(root, "pose_clean", [match_id])
            .filter(pl.col("frame").is_in(wanted))
            .select("frame", "player_id", "kp", "x_cm", "y_cm", "z_cm")
            .collect()
        )
        cov = (
            scan(root, "pose_coverage", [match_id])
            .filter(pl.col("frame").is_in(wanted))
            .select("frame", "player_id", "attack_sign", "usable")
            .collect()
        )
        self.cov = {(int(f), int(p)): (int(s), bool(u)) for f, p, s, u in cov.iter_rows()}
        self.proj: dict[tuple[int, int], float | None] = {}
        if (Path(root) / "occlusion" / f"match_id={match_id}").is_dir():  # the habit calibration
            occ = (
                scan(root, "occlusion", [match_id])
                .filter(pl.col("frame").is_in(wanted))
                .select("frame", "player_id", "projected_width_m")
                .collect()
            )
            self.proj = {(int(f), int(p)): w for f, p, w in occ.iter_rows()}
        self.kp: dict[tuple[int, int], np.ndarray] = {}
        for (frame, pid), chunk in rows.group_by("frame", "player_id"):
            arr = np.full((len(JOINTS), 3), np.nan, dtype=np.float32)
            ki = chunk["kp"].to_numpy().astype(int)
            for axis, col in enumerate(("x_cm", "y_cm", "z_cm")):
                arr[ki, axis] = chunk[col].to_numpy() / CM_PER_M
            self.kp[(int(frame), int(pid))] = arr
        medians = scan(root, "player_bone_medians", [match_id]).collect()
        self.medians = medians

    def at(self, frame: int, pid: int, sign: int) -> tuple[np.ndarray, bool]:
        """Keypoints at a 5 Hz frame in the instant's normalisation, and the Phase 2 flag."""
        kp = self.kp.get((frame, pid))
        s_clean, usable = self.cov.get((frame, pid), (sign, False))
        if kp is None:
            return np.full((len(JOINTS), 3), np.nan, np.float32), False
        out = kp.copy()
        out[:, :2] *= np.float32(s_clean * sign)
        return out, usable

    def instant(self, frame: int, ids: np.ndarray, sign: int) -> tuple[np.ndarray, np.ndarray]:
        """`(D, K, 3)` keypoints at `frame` (interpolated between the bracketing 5 Hz frames, at
        most 0.2 s apart) and `(D,)` usability — usable only if every frame used is."""
        before = frame - frame % STEP
        weight = (frame - before) / STEP
        kp = np.full((ids.size, len(JOINTS), 3), np.nan, np.float32)
        ok = np.zeros(ids.size, dtype=bool)
        for i, pid in enumerate(ids):
            a, ua = self.at(before, int(pid), sign)
            if weight == 0:
                kp[i], ok[i] = a, ua
                continue
            b, ub = self.at(before + STEP, int(pid), sign)
            kp[i] = interpolate_pose(a[None], b[None], weight)[0]
            ok[i] = ua and ub
        return kp, ok


def instant_bodies(
    bodies: Bodies, inst: dict, sign: int, defs: pl.DataFrame, origin: np.ndarray, cfg: Config
) -> pl.DataFrame:
    """The four width columns for the lane-defender rows of one instant."""
    ids = np.unique(defs["player_id"].to_numpy()).astype(np.int32)
    owner = np.searchsorted(ids, defs["player_id"].to_numpy())
    dirs = defs.select("ux", "uy").to_numpy().astype(np.float32)
    kp, ok = bodies.instant(int(inst["frame"]), ids, sign)
    scale = radius_scale(bodies.medians, ids, cfg) if bodies.medians.height else None
    band, full = cover.lane_widths(kp, JOINTS, owner, dirs, cfg, scale=scale, usable=ok)
    canon = cover.canonical_lane_widths(kp, JOINTS, owner, dirs, origin, cfg, usable=ok)
    before = int(inst["frame"]) - int(inst["frame"]) % STEP
    proj = [bodies.proj.get((before, int(p))) for p in defs["player_id"]]
    return defs.with_columns(
        pl.Series("width_measured_m", band, dtype=pl.Float32).fill_nan(None),
        pl.Series("width_full_m", full, dtype=pl.Float32).fill_nan(None),
        pl.Series("width_canonical_m", canon, dtype=pl.Float32).fill_nan(None),
        pl.Series("projected_width_m", proj, dtype=pl.Float32),
    )


def build_match(cfg: Config, match_id: int, instant: str, origin: str, with_body: bool) -> dict:
    pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
    events = scan(pq, "events", [match_id]).select(cover.EVENT_COLS).collect()
    roster = scan(pq, "players", [match_id]).select("player_id", "team_id", "is_gk").collect()
    dirs = coords.raw_directions_from_table(scan(pq, "match_meta", [match_id]).collect())
    seqs = scan(root, "sequences", [match_id]).select(
        pl.col("sequence_id").alias("phase_index"), "possession_id"
    )
    candidates, _ = cover.candidate_instants(events, cfg, instant)
    pos = positions(cfg, match_id, candidates["frame"].unique().to_list())
    inst, funnel = cover.possession_instants(events, pos, roster, cfg, instant)
    inst = inst.join(seqs.collect(), on="phase_index", how="left").with_columns(
        pl.col("possession_id").fill_null(-1).cast(pl.Int32)
    )

    bodies = None
    if with_body:
        frames = set()
        for f in inst["frame"].to_list():
            b = f - f % STEP
            frames |= {b, b + STEP}
        bodies = Bodies(cfg, match_id, frames)

    players = (
        pos.filter(pl.col("player_id") != BALL_ID)
        .join(roster, on="player_id", how="inner")
        .join(on_pitch(cfg, match_id), on="player_id", how="inner")
        .filter(pl.col("frame").is_between(pl.col("first_frame"), pl.col("last_frame")))
        .drop("first_frame", "last_frame")
    )
    funnel["player_rows_off_pitch"] = pos.filter(pl.col("player_id") != BALL_ID).height - (
        players.height
    )
    by_frame = players.partition_by("frame", as_dict=True)
    ball = {
        int(f): (x, y, d)
        for f, x, y, d in pos.filter(pl.col("player_id") == BALL_ID)
        .select("frame", "x_m", "y_m", "detected")
        .iter_rows()
    }
    lanes_out, shadow_out, exp_out = [], [], []
    for row in inst.iter_rows(named=True):
        frame = int(row["frame"])
        sign = coords.attack_sign(dirs, int(row["period"]), int(row["attacking_team_id"]))
        fx = by_frame[(frame,)].with_columns(pl.col("x_m") * sign, pl.col("y_m") * sign)
        bx, by, bd = ball.get(frame, (None, None, False))
        row = row | {
            "ball_x_m": np.nan if bx is None else bx * sign,
            "ball_y_m": np.nan if by is None else by * sign,
            "ball_detected": bool(bd),
        }
        o, _ = cover.lane_origin(row, fx, origin)
        keys = {"match_id": match_id, "instant_id": int(row["instant_id"])}
        exp_out.append(cover.exposure_rows(row, fx, o).with_columns(
            pl.lit(keys["instant_id"], pl.Int32).alias("instant_id")))  # fmt: skip
        lanes = cover.teammate_lanes(row, fx, cfg, origin)
        if lanes.height == 0:
            continue
        defs = cover.lane_defenders(lanes, fx, cfg)
        if bodies is not None and defs.height:
            defs = instant_bodies(bodies, row, sign, defs, o, cfg)
        else:
            defs = defs.with_columns(pl.lit(None, pl.Float32).alias(c) for c in WIDTH_COLS)
        lanes_out.append(
            lanes.select(
                *LANE_COLS, pl.col("rx").alias("receiver_x_m"), pl.col("ry").alias("receiver_y_m")
            ).with_columns(
                pl.lit(keys["instant_id"], pl.Int32).alias("instant_id"),
                pl.lit(row["event_id"], pl.String).alias("event_id"),
                pl.lit(frame, pl.Int32).alias("frame"),
                pl.lit(row["period"], pl.Int8).alias("period"),
                pl.lit(row["possession_id"], pl.Int32).alias("possession_id"),
                pl.lit(row["carrier_id"], pl.Int32).alias("carrier_id"),
                pl.lit(row["attacking_team_id"], pl.Int32).alias("attacking_team_id"),
            )
        )
        if defs.height:
            shadow_out.append(
                defs.drop("ux", "uy").with_columns(
                    pl.lit(keys["instant_id"], pl.Int32).alias("instant_id")
                )
            )
    return write_match(cfg, match_id, lanes_out, shadow_out, exp_out, instant, origin, funnel)


def write_match(cfg, match_id, lanes_out, shadow_out, exp_out, instant, origin, funnel) -> dict:
    root = cfg.paths.derived_root
    names = stage_names(instant, origin, cfg)
    if not lanes_out or not exp_out:
        raise ValueError(f"match {match_id}: no lanes at any kept instant ({funnel})")
    if not shadow_out:  # possible on a toy match, never on a real one; keep the schema
        shadow_out = [pl.DataFrame(schema={
            "receiver_id": pl.Int32, "player_id": pl.Int32, "along": pl.Float32,
            "perp_dist_m": pl.Float32, "defender_detected": pl.Boolean,
            **dict.fromkeys(WIDTH_COLS, pl.Float32), "instant_id": pl.Int32})]  # fmt: skip
    mid = pl.lit(match_id, pl.Int32).alias("match_id")
    lanes = pl.concat(lanes_out, how="vertical").with_columns(mid).select(
        "match_id", "instant_id", "receiver_id", "event_id", "frame", "period", "possession_id",
        "carrier_id", "attacking_team_id", "origin_is_carrier", "lane_m", "forward_m",
        "receiver_x_m", "receiver_y_m", "receiver_pressure_m", "receiver_detected", "chosen",
        "ends_in_pass",
    )  # fmt: skip
    shadow = pl.concat(shadow_out, how="vertical").with_columns(mid).select(
        "match_id", "instant_id", "receiver_id", "player_id", "along", "perp_dist_m",
        "defender_detected", *WIDTH_COLS,
    )  # fmt: skip
    exposure = (
        pl.concat(exp_out, how="vertical")
        .with_columns(mid)
        .select(
            "match_id", "instant_id", "player_id", "team_id", "present", "detected", "dist_ball_m"
        )
    )
    ck.write_chunk(lanes, ck.match_path(root, names["cover_lanes"], match_id), CoverLanes)
    ck.write_chunk(shadow, ck.match_path(root, names["cover_shadow"], match_id), CoverShadow)
    ck.write_chunk(exposure, ck.match_path(root, names["cover_exposure"], match_id), CoverExposure)
    summary = {
        "match_id": match_id,
        "lanes": lanes.height,
        "lane_defender_rows": shadow.height,
        "exposure_rows": exposure.height,
        "origin_is_carrier": int(
            lanes.group_by("instant_id")
            .agg(pl.col("origin_is_carrier").first())["origin_is_carrier"]
            .sum()
        ),  # fmt: skip
        "measured_rows": int(shadow["width_measured_m"].is_not_null().sum()),
        **funnel,
    }
    funnel_path = funnel_dir(cfg, names["cover_lanes"]) / f"match_id={match_id}.json"
    funnel_path.parent.mkdir(parents=True, exist_ok=True)
    funnel_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def funnel_dir(cfg: Config, stage: str) -> Path:
    """Per-match instant funnel and row counts, read back by `scripts/shadow_eval.py`."""
    return cfg.paths.outputs_root / "phase7b" / "funnel" / stage


def all_match_ids(cfg: Config) -> list[int]:
    return sorted(
        int(d.name.split("=")[1]) for d in (cfg.paths.parquet_root / "events").glob("match_id=*")
    )


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    instant: Annotated[
        str | None, typer.Option(help="Arm: pass_moment | every_5hz (default: shadow.instant).")
    ] = None,
    origin: Annotated[str, typer.Option(help="Arm: 'carrier' (default 'ball').")] = "ball",
    pose_only: Annotated[bool, typer.Option(help="Only the two pose matches.")] = False,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    instant = str(cfg.shadow.instant) if instant is None else instant
    primary = instant == str(cfg.shadow.instant) and origin == "ball"
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    names = stage_names(instant, origin, cfg)
    for stage in names.values():
        ck.begin_stage(root, stage, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else all_match_ids(cfg)
    if pose_only:
        ids = [m for m in ids if m in cfg.data.pose_match_ids]
    t0, total = time.perf_counter(), 0
    for mid in ids:
        if all(ck.chunk_done(ck.match_path(root, s, mid)) for s in names.values()):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"build_cover_shadow {mid}")
        t1 = time.perf_counter()
        with_body = primary and mid in cfg.data.pose_match_ids
        summary = build_match(cfg, mid, instant, origin, with_body)
        total += summary["lanes"]
        log_stage(log_dir, "build_cover_shadow", "match", table=names["cover_lanes"],
                  seconds=round(time.perf_counter() - t1, 1), **summary)  # fmt: skip
    if not match_id and not pose_only:  # a partial run never marks the stage complete
        for stage in names.values():
            ck.mark_stage_success(root, stage, total, cfg, sections=SECTIONS)
    log_stage(log_dir, "build_cover_shadow", "all", table=names["cover_lanes"], lanes=total,
              seconds=round(time.perf_counter() - t0, 1))  # fmt: skip


if __name__ == "__main__":
    app()
