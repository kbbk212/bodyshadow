"""The press tables (phase 7d): carrier lanes at every press instant, the presser flagged.

    uv run python -m scripts.build_press_shadow --config configs/paths.yaml [--force]

For each of the 20 matches: one instant per kept Phase 7c engagement of the press subtypes (and
`other`, for the arm), at the event's `frame_start`; 7b's lanes from the carrier to every outfield
teammate; every outfield defender on a lane, the presser flagged. On the pose matches the lane
defenders also get 7b's measured (ground band, full height), canonical and `projected_width_m`
widths. Positions, bodies and the on-pitch filter are 7b's (`scripts.build_cover_shadow`), reused.

Writes `press_lanes`, `press_shadow` (one file per match) and the instant funnel to
`outputs/phase7d/funnel/`. Needs `build_engagements` (and Phases 2-3 on the pose matches).
"""

import json
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io import coords
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import BALL_ID, PressLanes, PressShadow
from bodyshadow.io.stream import on_pitch
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import cover, press
from scripts.build_cover_shadow import (
    STEP,
    WIDTH_COLS,
    Bodies,
    all_match_ids,
    instant_bodies,
    positions,
)

app = typer.Typer(add_completion=False)
TABLES = ("press_lanes", "press_shadow")
SECTIONS = ("data", "stream", "pose", "anthropometry", "passblock", "shadow", "surrogate", "engage")
LANE_COLS = (
    "receiver_id", "lane_m", "forward_m", "receiver_pressure_m", "receiver_detected", "chosen",
    "ends_in_pass",
)  # fmt: skip


def build_match(cfg: Config, match_id: int, with_body: bool) -> dict:
    pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
    events = scan(pq, "events", [match_id]).collect()
    roster = scan(pq, "players", [match_id]).select("player_id", "team_id", "is_gk").collect()
    dirs = coords.raw_directions_from_table(scan(pq, "match_meta", [match_id]).collect())
    eng = scan(root, "engagements", [match_id]).collect()
    inst = press.press_instants(eng, events, roster, cfg, arm=True)
    funnel = {"instants": inst.height, "linked_possession": int(inst["linked"].sum())}
    pos = positions(cfg, match_id, inst["frame"].unique().to_list())
    players = (
        pos.filter(pl.col("player_id") != BALL_ID)
        .join(roster, on="player_id", how="inner")
        .join(on_pitch(cfg, match_id), on="player_id", how="inner")
        .filter(pl.col("frame").is_between(pl.col("first_frame"), pl.col("last_frame")))
        .drop("first_frame", "last_frame")
    )
    by_frame = players.partition_by("frame", as_dict=True)
    bodies = None
    if with_body:
        frames = set()
        for f in inst["frame"].to_list():
            b = f - f % STEP
            frames |= {b, b + STEP}
        bodies = Bodies(cfg, match_id, frames)

    drops = dict.fromkeys(("carrier_missing", "carrier_undetected", "presser_missing",
                           "presser_undetected", "no_lanes"), 0)  # fmt: skip
    lanes_out, shadow_out = [], []
    for row in inst.iter_rows(named=True):
        frame = int(row["frame"])
        fx = by_frame.get((frame,))
        if fx is None or row["attacking_team_id"] is None:
            drops["carrier_missing"] += 1
            continue
        sign = coords.attack_sign(dirs, int(row["period"]), int(row["attacking_team_id"]))
        fx = fx.with_columns(pl.col("x_m") * sign, pl.col("y_m") * sign)
        c = fx.filter(pl.col("player_id") == row["carrier_id"])
        if c.height == 0 or c["x_m"][0] is None:
            drops["carrier_missing"] += 1
            continue
        if bool(cfg.shadow.require_detected.carrier) and not bool(c["detected"][0]):
            drops["carrier_undetected"] += 1
            continue
        p = fx.filter(pl.col("player_id") == row["presser_id"])
        if p.height == 0 or p["x_m"][0] is None:
            drops["presser_missing"] += 1
            continue
        if not bool(p["detected"][0]):
            drops["presser_undetected"] += 1
            continue
        lanes = cover.teammate_lanes(row, fx, cfg, "carrier")
        if lanes.height == 0:
            drops["no_lanes"] += 1
            continue
        o = np.array([c["x_m"][0], c["y_m"][0]], dtype=np.float32)
        dist = float(np.hypot(p["x_m"][0] - o[0], p["y_m"][0] - o[1]))
        defs = cover.lane_defenders(lanes, fx, cfg)
        if bodies is not None and defs.height:
            defs = instant_bodies(bodies, row, sign, defs, o, cfg)
        else:
            defs = defs.with_columns(pl.lit(None, pl.Float32).alias(w) for w in WIDTH_COLS)
        meta = {
            "event_id": pl.lit(row["event_id"], pl.String),
            "frame": pl.lit(frame, pl.Int32),
            "period": pl.lit(row["period"], pl.Int8),
            "possession_id": pl.lit(row["possession_id"], pl.Int32),
            "carrier_id": pl.lit(row["carrier_id"], pl.Int32),
            "presser_id": pl.lit(row["presser_id"], pl.Int32),
            "subtype": pl.lit(row["subtype"], pl.String),
            "presser_dist_m": pl.lit(dist, pl.Float32),
        }
        lanes_out.append(
            lanes.select(
                *LANE_COLS, "attacking_team_id", pl.col("rx").alias("receiver_x_m"),
                pl.col("ry").alias("receiver_y_m"),
            ).with_columns(**meta)
        )  # fmt: skip
        if defs.height:
            shadow_out.append(
                defs.drop("ux", "uy").with_columns(
                    pl.lit(row["event_id"], pl.String).alias("event_id"),
                    (pl.col("player_id") == row["presser_id"]).alias("is_presser"),
                )
            )
    funnel |= drops
    return write_match(cfg, match_id, lanes_out, shadow_out, funnel)


def write_match(cfg: Config, match_id: int, lanes_out, shadow_out, funnel: dict) -> dict:
    root = cfg.paths.derived_root
    mid = pl.lit(match_id, pl.Int32).alias("match_id")
    lanes = press.mark_forward_lane(
        pl.concat(lanes_out, how="vertical").with_columns(
            mid, pl.col("subtype").cast(pl.Categorical)
        )
    ).select(
        "match_id", "event_id", "receiver_id", "frame", "period", "possession_id", "carrier_id",
        "presser_id", "attacking_team_id", "subtype", "presser_dist_m", "lane_m", "forward_m",
        "receiver_x_m", "receiver_y_m", "receiver_pressure_m", "receiver_detected", "chosen",
        "ends_in_pass", "is_forward_lane",
    )  # fmt: skip
    shadow = pl.concat(shadow_out, how="vertical").with_columns(mid).select(
        "match_id", "event_id", "receiver_id", "player_id", "is_presser", "along", "perp_dist_m",
        "defender_detected", *WIDTH_COLS,
    )  # fmt: skip
    ck.write_chunk(lanes, ck.match_path(root, "press_lanes", match_id), PressLanes)
    ck.write_chunk(shadow, ck.match_path(root, "press_shadow", match_id), PressShadow)
    summary = {
        "match_id": match_id,
        "kept_instants": lanes["event_id"].n_unique(),
        "with_forward_lane": lanes.filter(pl.col("is_forward_lane"))["event_id"].n_unique(),
        "lanes": lanes.height,
        "lane_defender_rows": shadow.height,
        "presser_rows": int(shadow["is_presser"].sum()),
        "presser_rows_measured": int(
            shadow.filter(pl.col("is_presser"))["width_measured_m"].is_not_null().sum()
        ),
        **funnel,
    }
    path = funnel_dir(cfg) / f"match_id={match_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def funnel_dir(cfg: Config) -> Path:
    return cfg.paths.outputs_root / "phase7d" / "funnel"


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    for stage in TABLES:
        ck.begin_stage(root, stage, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else all_match_ids(cfg)
    total = 0
    for mid in ids:
        if all(ck.chunk_done(ck.match_path(root, s, mid)) for s in TABLES):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"build_press_shadow {mid}")
        t0 = time.perf_counter()
        summary = build_match(cfg, mid, mid in cfg.data.pose_match_ids)
        total += summary["lanes"]
        secs = round(time.perf_counter() - t0, 1)
        log_stage(log_dir, "build_press_shadow", "match", seconds=secs, **summary)
    if not match_id:
        for stage in TABLES:
            ck.mark_stage_success(root, stage, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
