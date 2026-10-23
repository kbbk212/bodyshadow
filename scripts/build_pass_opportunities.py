"""Pass opportunities for every match (phase 7f): who could have reached each opponent pass.

    uv run python -m scripts.build_pass_opportunities --config configs/paths.yaml [--force]

For each kept pass (Phase 4a's `extract_passes`): release frame, ball speed, intended path to the
receiver's extrapolated position (never the provider's reception point, O13), lofted flag; for each
outfield defender detected at release, the margin under the 3D population reach and the 0 / 0.5 m
arms, and whether the next possession is that defender's interception or recovery
(`shadow/intercept.py`). Writes `pass_opportunities` (one file per match) and the per-match funnel
to `outputs/phase7f/funnel/`. Needs `reach_calibration`, `build_sequences`.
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
from bodyshadow.io.schemas import PassOpportunities
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.shadow import intercept
from bodyshadow.shadow.passes import extract_passes
from scripts.build_cover_shadow import all_match_ids
from scripts.reach_calibration import reach_path

app = typer.Typer(add_completion=False)
STAGE = "pass_opportunities"
SECTIONS = ("data", "stream", "passblock", "engage")


def build_match(cfg: Config, match_id: int, reach_m: float) -> dict:
    ic, fps = cfg.engage.intercept, int(cfg.data.tracking_fps)
    pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
    events = scan(pq, "events", [match_id]).collect()
    intercept.assert_no_reception_point(["pass_id", "receiver_id", "frame_event"])
    passes, funnel = extract_passes(events, scan(pq, "phases", [match_id]).collect(), cfg)
    counts = dict(funnel.counts)
    roster = (
        scan(pq, "players", [match_id])
        .select("player_id", "team_id", pl.col("is_gk").fill_null(False), "position_group")
        .collect()
    )
    w = int(ic.release_window_frames)
    cand = set()
    for f in passes["frame_event"].to_list():
        cand |= set(range(f - w, f + w + 1))
    ball = scan(pq, "ball", [match_id]).select("frame", "x_cm", "y_cm", "z_cm").collect()
    track_c = (
        scan(pq, "tracking", [match_id])
        .filter(pl.col("frame").is_in(sorted(cand)))
        .select("frame", "player_id", "x_cm", "y_cm", "is_detected")
        .collect()
    )
    rel = intercept.release_frames(passes, ball, track_c, w)
    passes = passes.join(rel, on="pass_id", how="inner").join(
        intercept.label_next(events), left_on="pass_id", right_on="event_id", how="left"
    )
    counts["release_found"] = passes.height
    j = int(ic.receiver_velocity_frames)
    need = set()
    for r in passes["release"].to_list():
        need |= set(range(r - j, r + j + 1))
    track = (
        scan(pq, "tracking", [match_id])
        .filter(pl.col("frame").is_in(sorted(need)))
        .select("frame", "player_id", "x_cm", "y_cm", "is_detected")
        .collect()
    )
    fr = intercept.Frames(ball, track)
    labels = scan(root, "frame_labels", [match_id]).select("frame", "possession_id").collect()
    poss = {int(f): (-1 if p is None else int(p)) for f, p in labels.iter_rows()}
    team_of = {int(p): int(t) for p, t, _, _ in roster.iter_rows()}
    gk = {int(p) for p, _, g, _ in roster.iter_rows() if g}
    group = {int(p): g for p, _, _, g in roster.iter_rows()}

    reaches = [reach_m, *[float(x) for x in ic.reach_arms_m]]
    lab_win, rec_win = float(ic.label_window_s) * fps, float(ic.recovery_window_s) * fps
    rows, reasons = [], {}
    n_int, n_int_outfield = 0, 0
    for p in passes.iter_rows(named=True):
        geom = intercept.pass_geometry(p, fr, cfg)
        if geom["reason"] is not None:
            reasons[geom["reason"]] = reasons.get(geom["reason"], 0) + 1
            continue
        r = int(p["release"])
        gap = (
            None
            if p["next_frame_start"] is None
            else int(p["next_frame_start"]) - int(p["frame_event"])
        )
        is_int = p["next_start_type"] == "pass_interception" and gap is not None and gap <= lab_win
        is_rec = p["next_start_type"] == "recovery" and gap is not None and gap <= rec_win
        n_int += int(is_int)
        n_int_outfield += int(
            is_int and p["next_player_id"] is not None and int(p["next_player_id"]) not in gk
        )
        # undetected defenders are stored too (deviation D1); the primary analysis keeps detected
        defs = [
            (pid, x, y, det)
            for pid, (x, y, det) in fr.players.get(r, {}).items()
            if pid in team_of and team_of[pid] != int(p["team_id"]) and pid not in gk
        ]
        if not defs:
            reasons["no_defenders"] = reasons.get("no_defenders", 0) + 1
            continue
        ids = np.array([d[0] for d in defs])
        xy = np.array([[d[1], d[2]] for d in defs], dtype=np.float64)
        m, along = intercept.margins(geom, xy, reaches, cfg)
        prim = m[:, 0]
        det = np.array([d[3] for d in defs], dtype=bool)
        better = prim[None, :] > prim[:, None]  # [i, j]: defender j beats defender i
        n_better = (better & det[None, :]).sum(axis=1)
        n_better_all = better.sum(axis=1)
        keep = m.max(axis=1) >= float(ic.store_margin_s)
        for i in np.flatnonzero(keep):
            pid = int(ids[i])
            rows.append(
                (
                    p["pass_id"],
                    pid,
                    team_of[pid],
                    int(p["period"]),
                    r,
                    poss.get(r - r % 2, -1),
                    float(m[i, 0]),
                    float(m[i, 1]),
                    float(m[i, 2]),
                    float(along[i]),
                    geom["length"],
                    geom["speed"],
                    geom["lofted"],
                    int(n_better[i]),
                    int(n_better_all[i]),
                    bool(det[i]),
                    bool(is_int and p["next_player_id"] == pid),
                    bool(is_rec and p["next_player_id"] == pid),
                    group.get(pid),
                    p["phase_type"],
                )
            )
    counts |= {f"drop_{k}": v for k, v in reasons.items()}
    counts["interceptions_after_kept_passes"] = n_int
    counts["interceptions_by_outfield"] = n_int_outfield
    df = (
        pl.DataFrame(
            rows,
            schema={
                "event_id": pl.String,
                "player_id": pl.Int32,
                "team_id": pl.Int32,
                "period": pl.Int8,
                "frame": pl.Int32,
                "possession_id": pl.Int32,
                "margin_s": pl.Float32,
                "margin_r0_s": pl.Float32,
                "margin_r05_s": pl.Float32,
                "along": pl.Float32,
                "path_m": pl.Float32,
                "ball_speed": pl.Float32,
                "lofted": pl.Boolean,
                "n_better": pl.Int16,
                "n_better_all": pl.Int16,
                "detected": pl.Boolean,
                "intercepted": pl.Boolean,
                "recovered": pl.Boolean,
                "position_group": pl.String,
                "phase_type": pl.String,
            },
            orient="row",
        )
        .with_columns(
            pl.lit(match_id, pl.Int32).alias("match_id"),
            pl.col("position_group").cast(pl.Categorical),
            pl.col("phase_type").cast(pl.Categorical),
        )
        .select(list(PassOpportunities.to_schema().columns))
    )
    ck.write_chunk(df, ck.match_path(root, STAGE, match_id), PassOpportunities)
    summary = {
        "match_id": match_id,
        "rows": df.height,
        "passes_kept": df["event_id"].n_unique(),
        "intercepted_rows": int(df["intercepted"].sum()),
        **counts,
    }
    path = cfg.paths.outputs_root / "phase7f" / "funnel" / f"match_id={match_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    reach_m = float(json.loads(reach_path(cfg).read_text(encoding="utf-8"))["population_reach_m"])
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else all_match_ids(cfg)
    total = 0
    for mid in ids:
        if ck.chunk_done(ck.match_path(root, STAGE, mid)):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"pass_opportunities {mid}")
        t0 = time.perf_counter()
        s = build_match(cfg, mid, reach_m)
        total += s["rows"]
        log_stage(
            log_dir,
            "build_pass_opportunities",
            "match",
            seconds=round(time.perf_counter() - t0, 1),
            reach_m=round(reach_m, 3),
            **s,
        )
    if not match_id:
        ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
