"""Back-line moments and line breaks for every match (phase 7m).

    uv run python -m scripts.build_backline --config configs/paths.yaml [--force]

Per defending team and match: the line's shape on 5 Hz frames, line breaks, and 1 Hz moments with the ball in
front of the line (`shadow/backline.py`). Writes `backline_moments` and `backline_breaks` (one file per match),
line keeping to `outputs/phase7m/line_keeping/` and the funnel to `outputs/phase7m/funnel/`.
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
from bodyshadow.io.schemas import BacklineBreaks, BacklineMoments
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import backline as bl
from bodyshadow.shadow import closeups
from scripts.build_cover_shadow import all_match_ids

app = typer.Typer(add_completion=False)
STAGES = ("backline_moments", "backline_breaks")
SECTIONS = ("data", "stream", "backline")


class Positions:
    """Positions of listed players on the given 5 Hz frames, attack-normalised through `sign`."""

    def __init__(
        self, track: pl.DataFrame, players: list[int], frames: np.ndarray, sign: np.ndarray
    ):
        self.players = players
        T, R = frames.size, len(players)
        self.x, self.y = np.full((T, R), np.nan), np.full((T, R), np.nan)
        self.det = np.zeros((T, R), bool)
        col = {p: i for i, p in enumerate(players)}
        d = track.filter(
            pl.col("player_id").is_in(players) & pl.col("frame").is_in(frames.tolist())
        )
        rows = np.searchsorted(frames, d["frame"].to_numpy())
        cols = np.array([col[int(p)] for p in d["player_id"].to_list()], dtype=np.int64)
        if rows.size:
            self.x[rows, cols] = d["x_cm"].cast(pl.Float64).to_numpy() / 100.0 * sign[rows]
            self.y[rows, cols] = d["y_cm"].cast(pl.Float64).to_numpy() / 100.0 * sign[rows]
            self.det[rows, cols] = d["is_detected"].fill_null(False).to_numpy()


def _line(p: Positions, depth: np.ndarray, cfg: Config) -> tuple[np.ndarray, int | None]:
    b = cfg.backline
    n = np.isfinite(depth).sum(axis=1)
    m = bl.modal_count(n, int(b.min_line), int(b.max_line))
    return (np.zeros(n.size, bool) if m is None else n == m), m


def team_match(cfg: Config, mid: int, team: int, f: pl.DataFrame, track: pl.DataFrame, roster: pl.DataFrame, half: float, shots: pl.DataFrame) -> tuple[dict | None, dict]:  # fmt: skip
    """Moments, breaks, line keeping and funnel counts for one defending team (§1-3)."""
    b = cfg.backline
    step = int(cfg.data.tracking_fps) // int(cfg.stream.subsample_hz)
    hold, clear = int(b.hold_frames), int(round(float(b.clear_s) * int(cfg.stream.subsample_hz)))
    funnel = {"frames": f.height, "line_frames": 0, "measured_frames": 0, "moments": 0, "breaks": 0}
    groups = list(b.line_groups)

    def pick(t: int, g: list[str]) -> list[int]:
        return roster.filter((pl.col("team_id") == t) & pl.col("position_group").is_in(g))[
            "player_id"
        ].to_list()

    frames = f["frame"].to_numpy()
    sign = f["sign"].to_numpy().astype(np.float64)
    other = int(f["attacking_team_id"][0])
    line = Positions(track, pick(team, groups), frames, sign)
    depth = half - line.x
    valid, size = _line(line, depth, cfg)
    if size is None:
        return None, funnel
    ball_depth = half - f["ball_x_cm"].cast(pl.Float64).to_numpy() / 100.0
    ball_y = f["ball_y_cm"].cast(pl.Float64).to_numpy() / 100.0
    n_det = (line.det & np.isfinite(depth)).sum(axis=1)
    measured = valid & (n_det == size)
    funnel["line_frames"], funnel["measured_frames"] = int(valid.sum()), int(measured.sum())
    poss = f["possession_id"].to_numpy()
    low = np.full(frames.size, np.inf)
    low[valid] = np.nanmin(depth[valid], axis=1)

    def breaks(margin: float) -> np.ndarray:
        return bl.break_starts(frames, poss, valid & (ball_depth <= low - margin), valid, hold, clear, step)  # fmt: skip

    start = breaks(float(b.behind_margin_m))
    funnel["breaks"] = int(start.size)
    fps = int(cfg.data.tracking_fps)
    bf, bp = frames[start], poss[start]
    behind = valid & (ball_depth <= low - float(b.behind_margin_m))
    keep = (frames % fps == 0) & valid & (n_det >= int(b.min_detected_arm)) & ~behind & ~bl.recent_break(frames, bf, int(round(float(b.recent_break_s) * fps)))  # fmt: skip
    idx = np.flatnonzero(keep)
    funnel["moments"] = int(measured[idx].sum())
    if idx.size == 0:
        return None, funnel
    f1, p1 = frames[idx], poss[idx]

    def window(s: float, margin_starts: np.ndarray | None = None) -> np.ndarray:
        st = start if margin_starts is None else margin_starts
        return bl.break_in_window(f1, p1, frames[st], poss[st], int(round(s * fps)))

    s_main = bl.shape(depth[idx], line.y[idx])
    mid_d = Positions(track, pick(team, [b.midfield_group]), frames, sign)
    with np.errstate(all="ignore"):
        md = np.where(mid_d.det, half - mid_d.x, np.nan)[idx]
        to_mid = bl._nan(np.nanmean, md, axis=1) - s_main["height"]
    att = Positions(track, pick(other, groups), frames, sign)
    att_depth = half + att.x
    att_valid, att_size = _line(att, att_depth, cfg)
    if att_size is None:
        s_att = {k: np.full(idx.size, np.nan) for k in ("height", "stagger", "max_gap")}
        att_mid = np.full(idx.size, np.nan)
    else:
        s_att = bl.shape(att_depth[idx], att.y[idx])
        for k in s_att:
            s_att[k] = np.where(att_valid[idx], s_att[k], np.nan)
        am = Positions(track, pick(other, [b.midfield_group]), frames, sign)
        att_mid = bl._nan(np.nanmean, half + am.x[idx], axis=1) - s_att["height"]
    ids = np.array(line.players, dtype=np.int32)
    near = ids[bl.nearest_player(line.y[idx], ball_y[idx])]
    mirror = ids[bl.nearest_player(line.y[idx], -ball_y[idx])]
    low_m, high_m = b.behind_margin_arms_m
    w_low, w_high = b.break_window_arms_s
    moved = {"height": s_main["height"], "stagger": s_main["stagger"], "max_gap": s_main["max_gap"], "to_mid": to_mid}  # fmt: skip
    moments = pl.DataFrame(
        {
            "frame": f1, "possession_id": p1, "measured": measured[idx], "n_detected": n_det[idx], "line_n": np.full(idx.size, size),
            "ball_depth_m": ball_depth[idx], "ball_y_abs_m": np.abs(ball_y[idx]),
            **{f"{k}_m": np.where(measured[idx], v, np.nan) for k, v in moved.items()},
            "att_height_m": s_att["height"], "att_stagger_m": s_att["stagger"], "att_max_gap_m": s_att["max_gap"], "att_to_mid_m": att_mid,
            "nearest_id": near, "nearest_mirror_id": mirror,
            "break_5s": window(float(b.break_window_s)), "break_3s": window(float(w_low)), "break_8s": window(float(w_high)),
            "break_5s_m0": window(float(b.break_window_s), breaks(float(low_m))), "break_5s_m3": window(float(b.break_window_s), breaks(float(high_m))),
            "shot_10s": closeups.shot_within(f1, np.full(idx.size, other), shots, int(round(float(b.shot_window_s) * fps))),
        }
    ).with_columns(pl.lit(team, pl.Int32).alias("team_id"), pl.lit(other, pl.Int32).alias("attacking_team_id"))  # fmt: skip
    near_b = ids[bl.nearest_player(line.y[start], ball_y[start])] if start.size else np.empty(0, np.int32)  # fmt: skip
    mir_b = ids[bl.nearest_player(line.y[start], -ball_y[start])] if start.size else np.empty(0, np.int32)  # fmt: skip
    brk = pl.DataFrame(
        {"frame": frames[start], "possession_id": bp, "responsible_id": near_b, "mirror_id": mir_b}
    ).with_columns(  # fmt: skip
        pl.lit(team, pl.Int32).alias("team_id"), pl.lit(other, pl.Int32).alias("attacking_team_id")
    )
    d = depth[measured]
    dev = d - bl._nan(np.nanmean, d, axis=1)[:, None]
    keeping = pl.DataFrame(
        {
            "player_id": ids,
            "team_id": np.full(ids.size, team, np.int32),
            "n": (np.isfinite(dev)).sum(axis=0).astype(np.int32),
            "line_dev_m": bl._nan(np.nanmean, dev, axis=0).astype(np.float32),
        }
    ).filter(pl.col("n") > 0)
    return {"moments": moments, "breaks": brk, "keeping": keeping}, funnel


def build_match(cfg: Config, mid: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
    meta = scan(pq, "match_meta", [mid]).collect()
    half = 0.5 * float(meta["pitch_length_m"][0])
    dirs = coords.raw_directions_from_table(meta)
    seq = scan(root, "sequences", [mid]).select("sequence_id", "period", pl.col("phase_type").cast(pl.String)).collect()  # fmt: skip
    lab = (
        scan(root, "frame_labels", [mid])
        .filter(pl.col("defending_team_id").is_not_null() & pl.col("ball_detected").fill_null(False) & pl.col("ball_x_cm").is_not_null() & pl.col("ball_y_cm").is_not_null())
        .collect()
        .join(seq, on="sequence_id", how="inner")
        .filter(pl.col("phase_type").is_null() | (pl.col("phase_type") != "set_play"))
        .sort("frame")
    )  # fmt: skip
    signs = {(int(p), int(t)): coords.attack_sign(dirs, int(p), int(t)) for p, t in lab.select("period", "attacking_team_id").unique().iter_rows()}  # fmt: skip
    lab = lab.with_columns(
        pl.struct("period", "attacking_team_id").map_elements(lambda r: signs[(int(r["period"]), int(r["attacking_team_id"]))], return_dtype=pl.Int8).alias("sign")
    )  # fmt: skip
    track = scan(pq, "tracking", [mid]).filter(pl.col("x_cm").is_not_null()).select("frame", "player_id", "x_cm", "y_cm", "is_detected").collect()  # fmt: skip
    roster = scan(pq, "players", [mid]).select("player_id", "team_id", pl.col("position_group").cast(pl.String)).collect()  # fmt: skip
    ev = scan(pq, "events", [mid]).filter(pl.col("end_type").cast(pl.String) == "shot").select(pl.col("frame_end").alias("frame"), "team_id").collect()  # fmt: skip
    mom, brk, keep, funnel = [], [], [], {}
    for (team,), f in lab.group_by(["defending_team_id"], maintain_order=True):
        res, fn = team_match(cfg, mid, int(team), f.sort("frame"), track, roster, half, ev)
        funnel[str(int(team))] = fn
        if res is not None:
            mom.append(res["moments"])
            brk.append(res["breaks"])
            keep.append(res["keeping"])
    lit = pl.lit(mid, pl.Int32).alias("match_id")

    def finish(parts: list[pl.DataFrame], schema) -> pl.DataFrame:
        cols = schema.to_schema().columns
        d = pl.concat(parts).with_columns(lit)
        return d.select([pl.col(c).cast(cols[c].dtype.type) for c in cols])

    moments = pl.concat(mom).with_columns(lit, pl.col(pl.Float64).fill_nan(None))
    cols = BacklineMoments.to_schema().columns
    moments = moments.select([pl.col(c).cast(cols[c].dtype.type) for c in cols])
    return moments, finish(brk, BacklineBreaks), pl.concat(keep).with_columns(lit), funnel


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, out, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "phase7m", cfg.paths.outputs_root / "logs"  # fmt: skip
    for st in STAGES:
        ck.begin_stage(root, st, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else all_match_ids(cfg)
    totals = dict.fromkeys(STAGES, 0)
    for mid in ids:
        paths = {st: ck.match_path(root, st, mid) for st in STAGES}
        if all(ck.chunk_done(p) for p in paths.values()):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"backline {mid}")
        t0 = time.perf_counter()
        m, b, keep, funnel = build_match(cfg, mid)
        ck.write_chunk(m, paths["backline_moments"], BacklineMoments)
        ck.write_chunk(b, paths["backline_breaks"], BacklineBreaks)
        totals["backline_moments"] += m.height
        totals["backline_breaks"] += b.height
        for sub, name, payload in (("line_keeping", f"match_id={mid}.parquet", keep), ("funnel", f"match_id={mid}.json", funnel)):  # fmt: skip
            (out / sub).mkdir(parents=True, exist_ok=True)
            if isinstance(payload, pl.DataFrame):
                payload.write_parquet(out / sub / name)
            else:
                (out / sub / name).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        log_stage(log_dir, "build_backline", "match", match_id=mid, seconds=round(time.perf_counter() - t0, 1), moments=m.height, breaks=b.height)  # fmt: skip
    if not match_id:
        for st in STAGES:
            ck.mark_stage_success(root, st, totals[st], cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
