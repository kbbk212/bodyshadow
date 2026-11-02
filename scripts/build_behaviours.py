"""The behaviour tables for every match (phase 7j).

    uv run python -m scripts.build_behaviours --config configs/paths.yaml [--force]

Writes `behaviour_units` (family E at `f0`, from 7c's kept engagements), `arrival_units` (E3, at the
first frame within `behaviour.arrival_m` of the carrier) and `run_units` (family R: off-ball runs and
the responsible defender), one file per match, plus the funnel and the O10 cross-tab of the run
fields to `outputs/phase7j/`. See `shadow/behaviours.py` and `docs/phase7j_analysis_plan.md`.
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
from bodyshadow.io.schemas import ArrivalUnits, BehaviourUnits, RunUnits
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import behaviours as bh
from bodyshadow.shadow import closeups, engage
from bodyshadow.surrogate.kinematics import kinematics
from scripts.build_cover_shadow import all_match_ids

app = typer.Typer(add_completion=False)
STAGES = ("behaviour_units", "arrival_units", "run_units")
SECTIONS = ("data", "stream", "surrogate", "engage", "behaviour")


class Match:
    def __init__(self, cfg: Config, mid: int):
        pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
        self.cfg, self.mid = cfg, mid
        self.fps = int(cfg.data.tracking_fps)
        self.step = self.fps // int(cfg.stream.subsample_hz)
        self.events = scan(pq, "events", [mid]).collect()
        self.players = scan(pq, "players", [mid]).collect()
        self.meta = scan(pq, "match_meta", [mid]).collect()
        self.half_len = 0.5 * float(self.meta["pitch_length_m"][0])
        self.dirs = coords.raw_directions_from_table(self.meta)
        self.track = scan(pq, "tracking", [mid]).select(
            "period", "frame", "player_id", "x_cm", "y_cm", "is_detected"
        ).collect()  # fmt: skip
        self.labels = scan(root, "frame_labels", [mid]).collect()
        self.idx = engage.label_index(self.labels, self.step)
        self.feats = scan(root, "surrogate_features", [mid]).select(
            "frame", "player_id", "team_id", "x_m", "y_m", "speed", "closing_speed_ball",
            "n_def_between_ball_goal", "is_detected", pl.col("phase_type").cast(pl.String),
        ).collect()  # fmt: skip
        self.eng = (
            scan(root, "engagements", [mid]).filter(pl.col("drop_reason").is_null()).collect()
        )
        shots = self.events.filter(pl.col("end_type").cast(pl.String) == "shot")
        self.shots = shots.select(pl.col("frame_end").alias("frame"), "team_id")
        self.carrier_team = dict(self.players.select("player_id", "team_id").iter_rows())

    def before_and_shot(self, frames: np.ndarray, teams: np.ndarray) -> dict[str, np.ndarray]:
        b = self.cfg.behaviour
        return {
            "progress_before_m": closeups.progress_before(self.idx, frames, teams, float(b.before_window_s), self.cfg).astype(np.float32),
            "shot_10s": closeups.shot_within(frames, teams, self.shots, int(round(float(b.shot_window_s) * self.fps))),
        }  # fmt: skip


def build_units(m: Match) -> pl.DataFrame:
    """Family E at `f0`: 7c's columns, the engager's position and speed, and the behaviours."""
    u = m.eng.with_columns(
        pl.col("carrier_id")
        .replace_strict(m.carrier_team, default=-2, return_dtype=pl.Int32)
        .alias("att")
    )
    f = m.feats.select(
        "frame", "player_id", pl.col("x_m").alias("ex"), pl.col("y_m").alias("ey"), pl.col("speed").alias("defender_speed")
    )  # fmt: skip
    u = u.join(f, on=["frame", "player_id"], how="left")
    u = bh.engagement_geometry(u, m.half_len)
    ctx = bh.team_context(u.drop_nulls(["ex", "team_id", "carrier_x_m"]), m.feats, m.half_len)
    links = m.events.select("event_id", "associated_player_possession_event_id")
    starts = m.events.select(
        pl.col("event_id").alias("associated_player_possession_event_id"), pl.col("frame_start").alias("poss_start")
    )  # fmt: skip
    u = (
        u.join(ctx, on="event_id", how="left")
        .join(links, on="event_id", how="left")
        .join(starts, on="associated_player_possession_event_id", how="left")
        .with_columns(
            ((pl.col("frame") - pl.col("poss_start")) / m.fps).cast(pl.Float32).alias("e4")
        )
    )
    extra = m.before_and_shot(u["frame"].to_numpy(), u["att"].to_numpy())
    return (
        u.with_columns(
            pl.Series("progress_before_m", extra["progress_before_m"]).fill_nan(None),
            pl.Series("shot_10s", extra["shot_10s"]),
            pl.lit(m.mid, pl.Int32).alias("match_id"),
            pl.col("defender_speed", "e2").cast(pl.Float32),
            pl.col("team_id").cast(pl.Int32),
        )
        .select(list(BehaviourUnits.to_schema().columns))
        .sort("frame", "event_id")
    )


def build_arrivals(m: Match, cfg: Config) -> pl.DataFrame:
    """E3: the same situation read at arrival, with the speed drop and the placebo's speed drop."""
    b = cfg.behaviour
    eng = m.eng.filter(pl.col("subtype").cast(pl.String).is_in(list(cfg.engage.subtypes))).join(
        m.events.select("event_id", "frame_end"), on="event_id"
    )
    five = m.track.filter(pl.col("frame") % m.step == 0)
    arr = bh.first_within(eng, five, float(b.arrival_m), m.step)
    u = eng.select(
        "event_id", "player_id", "carrier_id", "team_id", "subtype", "position_group", "period"
    ).join(arr, on="event_id")
    u = u.with_columns(
        pl.col("carrier_id").replace_strict(m.carrier_team, default=-2, return_dtype=pl.Int32).alias("carrier_team_id"),
        pl.col("team_id").cast(pl.Int32),
    )  # fmt: skip
    frames, teams = u["frame"].to_numpy(), u["carrier_team_id"].to_numpy()
    p = m.idx.pos(frames)
    prog, _ = engage.ball_progress(m.idx, frames, teams, float(cfg.engage.horizon_s), cfg)
    lost = engage.lost_within(
        m.idx, frames, u["team_id"].fill_null(-2).to_numpy(), cfg.engage.lost_window_s, cfg
    )
    extra = m.before_and_shot(frames, teams)
    u = u.with_columns(
        pl.Series("possession_id", np.where(p >= 0, m.idx.possession[np.maximum(p, 0)], -1)).cast(
            pl.Int32
        ),
        pl.Series("progress_m", prog.astype(np.float32)).fill_nan(None),
        pl.Series("lost_3s", lost),
        pl.Series("progress_before_m", extra["progress_before_m"]).fill_nan(None),
        pl.Series("shot_10s", extra["shot_10s"]),
    )
    carriers = m.track.filter(pl.col("player_id").is_in(u["carrier_id"].unique().implode()))
    car = engage.carrier_state(
        carriers, u.select("event_id", "frame", "carrier_id", "carrier_team_id"), m.dirs, cfg
    )
    lag = int(round(float(b.arrival_lag_s) * m.fps))
    now = m.feats.select(
        "frame", "player_id", pl.col("x_m").alias("ex"), pl.col("y_m").alias("ey"), pl.col("speed").alias("defender_speed"),
        pl.col("closing_speed_ball").alias("closing_speed"), pl.col("n_def_between_ball_goal").cast(pl.Int8).alias("n_def_between"),
        pl.col("phase_type").fill_null("fallback"),
    )  # fmt: skip
    earlier = m.feats.select(
        (pl.col("frame") + lag).cast(pl.Int32).alias("frame"),
        "player_id",
        pl.col("speed").alias("speed_lag"),
    )
    u = (
        u.join(car, on="event_id", how="left")
        .join(now, on=["frame", "player_id"], how="left")
        .join(earlier, on=["frame", "player_id"], how="left")
        .with_columns(
            ((pl.col("ex") - pl.col("carrier_x_m")) ** 2 + (pl.col("ey") - pl.col("carrier_y_m")) ** 2).sqrt().alias("dist_carrier_m"),
            (bh.goal_dist(pl.col("ex"), pl.col("ey"), m.half_len) < bh.goal_dist(pl.col("carrier_x_m"), pl.col("carrier_y_m"), m.half_len)).alias("goal_side"),
            (pl.col("speed_lag") - pl.col("defender_speed")).alias("e3"),
        )
    )  # fmt: skip
    pool = (
        m.feats.filter(pl.col("is_detected").fill_null(False))
        .select("frame", pl.col("player_id").alias("q"), "team_id", pl.col("x_m").alias("qx"), pl.col("y_m").alias("qy"), pl.col("speed").alias("qs"))
        .join(earlier.rename({"player_id": "q", "speed_lag": "qlag"}), on=["frame", "q"])
    )  # fmt: skip
    plc = (
        u.select("event_id", "frame", "player_id", "team_id", "carrier_x_m", "carrier_y_m")
        .join(pool, on=["frame", "team_id"])
        .filter(pl.col("q") != pl.col("player_id"))
        .with_columns(((pl.col("qx") - pl.col("carrier_x_m")) ** 2 + (pl.col("qy") - pl.col("carrier_y_m")) ** 2).sqrt().alias("placebo_dist_m"))
        .filter(pl.col("placebo_dist_m") >= float(b.placebo_min_dist_m))
        .sort("placebo_dist_m")
        .group_by("event_id", maintain_order=True)
        .first()
        .select("event_id", (pl.col("qlag") - pl.col("qs")).alias("placebo_e3"), "placebo_dist_m")
    )  # fmt: skip
    return (
        u.join(plc, on="event_id", how="left")
        .with_columns(
            pl.lit(m.mid, pl.Int32).alias("match_id"),
            pl.col("phase_type").cast(pl.Categorical),
            pl.col("dist_carrier_m", "carrier_x_m", "carrier_y_m", "carrier_speed", "closing_speed", "defender_speed", "e3", "placebo_e3", "placebo_dist_m").cast(pl.Float32),
        )
        .select(list(ArrivalUnits.to_schema().columns))
        .sort("frame", "event_id")
    )  # fmt: skip


def build_runs(m: Match, cfg: Config, funnel: dict) -> pl.DataFrame:
    b = cfg.behaviour
    runs = m.events.filter(pl.col("event_type").cast(pl.String) == "off_ball_run").filter(
        pl.col("player_id").is_not_null() & pl.col("team_id").is_not_null()
    )
    funnel["runs"] = runs.height
    windows = {
        "": float(b.run_window_s),
        "_short": float(b.run_window_arms_s[0]),
        "_long": float(b.run_window_arms_s[1]),
    }
    min_dur = min(windows.values())
    runs = runs.filter(pl.col("duration_s") >= min_dur)
    pos = m.track.select("period", "frame", "player_id", (pl.col("x_cm").cast(pl.Float32) / bh.CM_PER_M).alias("x"),
                         (pl.col("y_cm").cast(pl.Float32) / bh.CM_PER_M).alias("y"), "is_detected")  # fmt: skip
    kin = kinematics(pos, m.fps, cfg.surrogate)
    ta = bh.TrackArrays(kin.select("frame", "player_id", "x", "y", "vx", "vy", "is_detected"))
    speed = {
        (int(f), int(p)): s
        for f, p, s in kin.filter(pl.col("frame") % m.step == 0)
        .select("frame", "player_id", "speed")
        .iter_rows()
    }
    roster = m.players.select(
        "player_id",
        "team_id",
        pl.col("is_gk").fill_null(False),
        pl.col("position_group").cast(pl.String),
    )
    defenders = {
        t: [int(p) for p, tt, g, _ in roster.iter_rows() if tt == t and not g]
        for t in roster["team_id"].unique().to_list()
    }
    group = {int(p): g for p, _, _, g in roster.iter_rows()}
    phase = dict(
        scan(cfg.paths.derived_root, "sequences", [m.mid])
        .select("sequence_id", pl.col("phase_type").cast(pl.String).fill_null("fallback"))
        .collect()
        .iter_rows()
    )
    rows, drops = [], {}
    for r in runs.iter_rows(named=True):
        f0 = int(r["frame_start"]) // m.step * m.step
        team, runner = int(r["team_id"]), int(r["player_id"])
        reason = None
        p = int(m.idx.pos(np.array([f0]))[0])
        if p < 0 or int(m.idx.team[p]) != team:
            reason = "label_mismatch"
        rp = ta.at(runner, f0)
        if reason is None and rp is None:
            reason = "runner_missing"
        if reason is None:
            others = [t for t in defenders if t != team]
            cand = [
                (float(np.hypot(q[0] - rp[0], q[1] - rp[1])), d)
                for d in defenders[others[0]]
                if (q := ta.at(d, f0)) is not None
            ]
            if not cand:
                reason = "no_defender"
        if reason is None:
            _, dfd = min(cand)
            if not bool(ta.p[dfd]["det"][f0 - ta.first]):
                reason = "defender_undetected"
        if reason is not None:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        sign = float(coords.attack_sign(m.dirs, int(r["period"]), team))
        res = {w: bh.run_behaviours(ta, runner, dfd, f0, sign, m.half_len, s, cfg) if float(r["duration_s"]) >= s else None
               for w, s in windows.items()}  # fmt: skip
        base = next((x for x in res.values() if x is not None), None)
        if base is None:
            drops["window_missing"] = drops.get("window_missing", 0) + 1
            continue
        seq = int(m.idx.sequence[p])
        row = {
            "event_id": r["event_id"], "frame": f0, "runner_id": runner, "player_id": dfd, "team_id": int(roster.filter(pl.col("player_id") == dfd)["team_id"][0]),
            "possession_id": int(m.idx.possession[p]), "subtype": None if r["event_subtype"] is None else str(r["event_subtype"]), "position_group": group.get(dfd),
            "phase_type": phase.get(seq, "fallback"), "duration_s": float(r["duration_s"]), "targeted": bool(r["targeted"]), "received": bool(r["received"]),
            "dangerous": bool(r["dangerous"]), "runner_x_m": sign * rp[0], "runner_y_m": sign * rp[1], "dist_start_m": base["dist_start_m"],
            "defender_speed": speed.get((f0, dfd)), "runner_speed": speed.get((f0, runner)), "goal_side_at_f0": base["goal_side_at_f0"], "att": team,
        }  # fmt: skip
        for w, x in res.items():
            for c in ("r1", "r2", "r3"):
                row[f"{c}{w}"] = None if x is None else x[c]
        rows.append(row)
    funnel["run_drops"] = drops
    d = pl.DataFrame(rows, infer_schema_length=None)
    extra = m.before_and_shot(d["frame"].to_numpy(), d["att"].to_numpy())
    floats = [
        "duration_s",
        "runner_x_m",
        "runner_y_m",
        "dist_start_m",
        "defender_speed",
        "runner_speed",
        "r1",
        "r3",
        "r1_short",
        "r3_short",
        "r1_long",
        "r3_long",
    ]
    d = d.with_columns(
        pl.Series("progress_before_m", extra["progress_before_m"]).fill_nan(None),
        pl.Series("shot_10s", extra["shot_10s"]),
        pl.lit(m.mid, pl.Int32).alias("match_id"),
        pl.col("frame", "runner_id", "player_id", "team_id", "possession_id").cast(pl.Int32),
        pl.col(floats).cast(pl.Float32).fill_nan(None),
        pl.col("subtype", "position_group", "phase_type").cast(pl.Categorical),
    )  # fmt: skip
    return d.select(list(RunUnits.to_schema().columns)).sort("frame", "event_id")


def build_match(cfg: Config, mid: int) -> dict:
    m = Match(cfg, mid)
    root = cfg.paths.derived_root
    funnel: dict = {"match_id": mid}
    units, arrivals, runs = build_units(m), build_arrivals(m, cfg), build_runs(m, cfg, funnel)
    ck.write_chunk(units, ck.match_path(root, STAGES[0], mid), BehaviourUnits)
    ck.write_chunk(arrivals, ck.match_path(root, STAGES[1], mid), ArrivalUnits)
    ck.write_chunk(runs, ck.match_path(root, STAGES[2], mid), RunUnits)
    funnel |= {"units": units.height, "arrivals": arrivals.height, "run_units": runs.height}
    path = cfg.paths.outputs_root / "phase7j" / "funnel" / f"match_id={mid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(funnel, indent=1), encoding="utf-8")
    return funnel


def leak_check(cfg: Config) -> dict:
    """O10 cross-tab: the run fields against each other and against duration."""
    r = scan(cfg.paths.parquet_root, "events").filter(pl.col("event_type").cast(pl.String) == "off_ball_run").select("targeted", "received", "dangerous", "duration_s").collect()  # fmt: skip
    tab = r.group_by("targeted", "received", "dangerous").agg(pl.len().alias("n"), pl.col("duration_s").median().alias("median_duration_s")).sort("targeted", "received", "dangerous")  # fmt: skip
    by = r.group_by("targeted").agg(pl.len().alias("n"), pl.col("duration_s").median().alias("median_duration_s"), (pl.col("duration_s") >= 1.5).mean().alias("share_ge_1_5s"))  # fmt: skip
    return {"cross_tab": tab.to_dicts(), "by_targeted": by.to_dicts()}


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    for s in STAGES:
        ck.begin_stage(root, s, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else all_match_ids(cfg)
    total = 0
    for mid in ids:
        if all(ck.chunk_done(ck.match_path(root, s, mid)) for s in STAGES):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"behaviours {mid}")
        t0 = time.perf_counter()
        f = build_match(cfg, mid)
        total += f["units"]
        log_stage(
            log_dir, "build_behaviours", "match", seconds=round(time.perf_counter() - t0, 1), **f
        )
    if not match_id:
        for s in STAGES:
            ck.mark_stage_success(root, s, total, cfg, sections=SECTIONS)
        out = cfg.paths.outputs_root / "phase7j" / "run_field_crosstab.json"
        out.write_text(json.dumps(leak_check(cfg), indent=1), encoding="utf-8")


if __name__ == "__main__":
    app()
