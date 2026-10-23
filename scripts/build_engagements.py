"""Engagement units for every match, then the O10 leak cross-tab of the provider fields (phase 7c).

    uv run python -m scripts.build_engagements --config configs/paths.yaml [--force]

Stage `engagements`: one file per match, every candidate `on_ball_engagement` with its drop reason,
the carrier's progress, the engager's predicted facing, the covariates and the placebo defender
(`shadow/engage.py`, pre-registered in `docs/phase7c_analysis_plan.md`). Needs `build_sequences`,
`build_surrogate_features`, `surrogate_apply`, and `compute_occlusion` on the pose matches.

Then `outputs/phase7c/leak_check.json`: every provider engagement field cross-tabbed against
`progress_m >= engage.progress_threshold_m` and against the `pass_outcome` of the associated
possession. A field set on only one side of an outcome is flagged (the `high_pass` pattern).
"""

import json
import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io import raw
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import Engagements
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram, rss_mb
from bodyshadow.shadow import engage

app = typer.Typer(add_completion=False)
STAGE = "engagements"
SECTIONS = ("data", "stream", "surrogate", "engage")
LEAK_BOOL = (
    "force_backward", "beaten_by_possession", "beaten_by_movement", "stop_possession_danger",
    "reduce_possession_danger", "goal_side_start",
)  # fmt: skip
LEAK_CAT = ("pressing_chain_end_type",)
LEAK_NUM = ("angle_of_engagement", "interplayer_distance_start_m")


def load(cfg: Config, match_id: int) -> engage.MatchData:
    pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
    events = scan(pq, "events", [match_id]).select(engage.EVENT_COLS).collect()
    players = scan(pq, "players", [match_id]).collect()
    units = engage.candidates(events, players, cfg)
    frames = units["frame"].unique().implode()
    carriers = units["carrier_id"].drop_nulls().unique().implode()
    at_units = pl.col("frame").is_in(frames)
    occ = None
    if match_id in cfg.data.pose_match_ids:
        occ = (
            scan(root, "occlusion", [match_id])
            .filter(at_units)
            .select("frame", "player_id", "facing_cos", "facing_sin")
            .collect()
        )
    return engage.MatchData(
        match_id=match_id,
        events=events,
        players=players,
        labels=scan(root, "frame_labels", [match_id]).collect(),
        sequences=scan(root, "sequences", [match_id]).select("sequence_id", "phase_type").collect(),
        feats=scan(root, "surrogate_features", [match_id])
        .filter(at_units)
        .select("frame", "player_id", "team_id", *engage.DEFENDER_COLS)
        .collect(),
        pred=scan(root, "surrogate_pred", [match_id])
        .filter(at_units)
        .select("frame", "player_id", "usable", "facing_cos_hat", "width_hat")
        .collect(),
        track=scan(pq, "tracking", [match_id])
        .filter(pl.col("player_id").is_in(carriers))
        .select("period", "frame", "player_id", "x_cm", "y_cm", "is_detected")
        .collect(),
        match_meta=scan(pq, "match_meta", [match_id]).collect(),
        occlusion=occ,
    )


def run_match(cfg: Config, match_id: int) -> dict:
    path = ck.match_path(cfg.paths.derived_root, STAGE, match_id)
    if ck.chunk_done(path):
        return {"match_id": match_id, "skipped": True}
    t0 = time.perf_counter()
    assert_available_ram(cfg.runtime.min_free_ram_gb, f"engagements {match_id}")
    df = engage.engagement_units(load(cfg, match_id), cfg)
    ck.write_chunk(df, path, Engagements)
    kept = df.filter(pl.col("drop_reason").is_null())
    return {
        "match_id": match_id,
        "candidates": df.height,
        "kept": kept.height,
        "drops": {
            str(k): int(v)
            for k, v in df.group_by("drop_reason").len().drop_nulls("drop_reason").iter_rows()
        },
        "rss_mb": round(rss_mb()),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def leak_check(cfg: Config, ids: list[int]) -> dict:
    """Provider fields vs the primary outcome and vs the associated possession's pass outcome."""
    thr = float(cfg.engage.progress_threshold_m)
    units = (
        scan(cfg.paths.derived_root, STAGE, ids)
        .filter(pl.col("drop_reason").is_null())
        .select("match_id", "event_id", (pl.col("progress_m") >= thr).alias("progress_10m"))
        .collect()
    )
    ev = scan(cfg.paths.parquet_root, "events", ids).collect()
    fields = ev.select(
        "match_id", "event_id", "associated_player_possession_event_id",
        *LEAK_BOOL, *LEAK_CAT, *LEAK_NUM,
    )  # fmt: skip
    passes = ev.select(
        "match_id",
        pl.col("event_id").alias("associated_player_possession_event_id"),
        pl.col("pass_outcome").cast(pl.String),
    )
    t = units.join(fields, on=["match_id", "event_id"], how="left").join(
        passes, on=["match_id", "associated_player_possession_event_id"], how="left"
    )
    out: dict = {"n_units": t.height, "outcomes": {}}
    for outcome in ("progress_10m", "pass_outcome"):
        rows = t.drop_nulls(outcome)
        res = {}
        for f in (*LEAK_BOOL, *LEAK_CAT):
            ind = pl.col(f).cast(pl.String).is_not_null()
            if f in LEAK_BOOL:
                ind = pl.col(f).fill_null(False)
            tab = rows.group_by(outcome).agg(
                pl.len().alias("n"), ind.sum().alias("set"), ind.mean().alias("rate")
            )
            sets = tab["set"].to_list()
            res[f] = {
                "by_outcome": {
                    str(r[outcome]): {
                        "n": r["n"],
                        "set": r["set"],
                        "rate": round(float(r["rate"]), 4),
                    }
                    for r in tab.iter_rows(named=True)
                },
                "one_sided": bool(len(sets) > 1 and min(sets) == 0 and max(sets) > 0),
            }
        for f in LEAK_NUM:
            tab = rows.group_by(outcome).agg(pl.col(f).mean().alias("mean"), pl.len().alias("n"))
            means = {
                str(r[outcome]): {"n": r["n"], "mean": round(float(r["mean"]), 3)}
                for r in tab.iter_rows(named=True)
            }
            res[f] = {"by_outcome": means}
        out["outcomes"][outcome] = {"n": rows.height, "fields": res}
    out["flagged"] = sorted(
        {f for o in out["outcomes"].values() for f, r in o["fields"].items() if r.get("one_sided")}
    )
    return out


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    ids = list(match_id) if match_id else raw.list_match_ids(cfg.paths.raw_root)
    for mid in ids:
        stats = run_match(cfg, mid)
        log_stage(log_dir, "build_engagements", "skip" if stats.get("skipped") else "done",
                  **stats)  # fmt: skip
    total = scan(root, STAGE).select(pl.len()).collect().item()
    ck.mark_stage_success(root, STAGE, total, cfg, sections=SECTIONS)

    leak = leak_check(cfg, ids)
    out_dir = cfg.paths.outputs_root / "phase7c"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leak_check.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")
    log_stage(log_dir, "build_engagements", "leak_check", flagged=leak["flagged"],
              n_units=leak["n_units"])  # fmt: skip


if __name__ == "__main__":
    app()
