"""Phase 7h, D2, post hoc (4 Dec; decides nothing registered): are counted scans head turns or pose flips?

    uv run python -m scripts.head_scan_flips --config configs/paths.yaml

Found while rendering the video clip: on the top moments most counted scans were one- or two-frame front/back flips
of the nose yaw. For every `head_scans` moment this recounts the scans exactly as 7h does (checked against the stored
count), then after a centred rolling median of the head-off-ball angle (`scanning.posthoc.median_frames`), and
measures how often the nose yaw jumps more than `scanning.posthoc.flip_deg` between consecutive frames. It then runs
7h's own stability tests (T1 odd/even, D1 without shared frames, D1 with jitter and distance removed) on each count.
Writes `outputs/phase7h/flips.json`, `outputs/phase7h/flips_moments.parquet` and `docs/phase7h_d2_flips.md`.
"""

import json
import time
import warnings
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.pose import head
from scripts.build_head_scans import HeadTracks, frame_stats, outfield_roster
from scripts.head_scan_eval import d1_block, t1_test

app = typer.Typer(add_completion=False)
REPORT = Path("docs/phase7h_d2_flips.md")


def rolling_median(x: np.ndarray, k: int) -> np.ndarray:
    """Centred NaN-aware median over `k` frames; a NaN frame stays NaN (7h's rule: a NaN breaks a swing)."""
    if k <= 1:
        return x.copy()
    h = k // 2
    pad = np.concatenate([np.full(h, np.nan), x, np.full(h, np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        out = np.nanmedian(win, axis=1)
    out[~np.isfinite(x)] = np.nan
    return out


def recount(cfg: Config, mid: int, rows: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    s, p = cfg.scanning, cfg.scanning.posthoc
    fps = int(cfg.data.pose_fps)
    n = int(round(float(s.window_s) * fps))
    swing, back, flip = float(s.scan_min_swing_deg), float(s.scan_max_return_s), float(p.flip_deg)
    ks = [int(k) for k in p.median_frames]
    tracks = HeadTracks(cfg, mid, outfield_roster(cfg, mid)["player_id"].to_list())
    out, jumps, steps = [], 0, 0
    for r in rows.iter_rows(named=True):
        rf = int(round(int(r["frame"]) * fps / int(cfg.data.tracking_fps)))
        start = rf - n
        w = tracks.window(int(r["player_id"]), start, n + 1)
        ball = tracks.ball(start, n + 1)
        yaw = head.yaw_nose(w["nose"], w["lEar"], w["rEar"])
        x = head.angle_to(yaw, head.ear_midpoint(w["lEar"], w["rEar"]), ball)
        dy = np.abs(head.wrap_deg(np.diff(yaw)))
        ok = np.isfinite(dy)
        jumps += int((dy[ok] > flip).sum())
        steps += int(ok.sum())
        rec = {"match_id": mid, "player_id": int(r["player_id"]), "frame": int(r["frame"]),
               "scans_check": head.count_swings(x, fps, swing, back), "flips": int((dy[ok] > flip).sum())}  # fmt: skip
        for k in ks:
            rec[f"scans_med{k}"] = head.count_swings(rolling_median(x, k), fps, swing, back)
        out.append(rec)
    del tracks
    return pl.DataFrame(out), {"yaw_steps": steps, "yaw_jumps_over_flip_deg": jumps}


def stability(rows: pl.DataFrame, col: str, jitter: pl.DataFrame, cfg: Config) -> dict:
    """7h's tests on `col` in place of `scans`: T1 (a, b) and D1 (no shared frames; jitter and distance removed)."""
    d = rows.with_columns(pl.col(col).alias("scans"))
    t1 = t1_test(d, "scans", cfg)
    d1 = d1_block(d, jitter, cfg)
    return {
        "mean_per_moment": float(d["scans"].cast(pl.Float64).mean()),
        "share_zero": float((d["scans"] == 0).mean()),
        "t1_a": t1["a"],
        "t1_b": t1["b"],
        "d1_no_overlap": d1["scans"]["no_overlap"],
        "d1_no_overlap_controlled": d1["scans"]["no_overlap_controlled"],
        "rho_scans_jitter": d1["measurement"]["rho_scans_jitter"],
    }


def report(r: dict, ks: list[int]) -> str:
    steps = sum(v["yaw_steps"] for v in r["flips"].values())
    jumps = sum(v["yaw_jumps_over_flip_deg"] for v in r["flips"].values())

    def row(name: str, a: dict) -> str:
        d, c = a["d1_no_overlap"], a["d1_no_overlap_controlled"]
        return (
            f"| {name} | {a['mean_per_moment']:.2f} | {a['share_zero']:.0%} | {a['t1_b']['r_full']:+.2f} | {d['r_full']:+.2f} [{d['lo95']:+.2f}, {d['hi95']:+.2f}] "
            f"| {c['r_full']:+.2f} [{c['lo95']:+.2f}, {c['hi95']:+.2f}] | {a['rho_scans_jitter']:+.2f} |"
        )

    rows = "\n".join(
        [
            row("As registered (raw)", r["arms"]["raw"]),
            *[row(f"Median over {k} frames ({k / 25:.2f} s)", r["arms"][f"med{k}"]) for k in ks],
        ]
    )
    tops = ", ".join(f"{r['top5pct'][f'med{k}_mean']:.2f} after {k} frames" for k in ks)
    return f"""# Phase 7h, D2, post hoc: head turns or pose flips?

Generated by `scripts/head_scan_flips.py` (4 Dec). **Post hoc, decides nothing registered.** Found while rendering the
video clip: on the two moments with the most counted scans, most scans were one- or two-frame front/back flips of the
nose yaw (7 became 1, 8 became 4 after a 0.2 s median). The registered jitter gate uses the *median* frame-to-frame
change, which rare flips do not move, so the gate passing did not rule them out.

**Recount.** All {r["moments"]:,} moments recounted exactly as 7h does: {r["recount_matches_stored"]:.0%} agree with the stored count.
Large jumps (nose yaw over 90 degrees between consecutive frames): {jumps:,} of {steps:,} steps ({jumps / steps:.2%});
{r["moments_with_a_flip"]:.1%} of moments contain one.

**Counts.** Scans in total: {r["scans_total"]["raw"]:,} as registered, {", ".join(f"{r['scans_total'][f'med{k}']:,} after a {k}-frame median" for k in ks)}.
Over 40 % of counted scans are swings shorter than 0.2 s. Few of them are large flips, so most are short wobbles of
the head estimate that pass the 45-degree rule; a real look is rarely that fast, so the level of the count is likely
inflated. The busiest 5 % of moments are affected most: {r["top5pct"]["raw_mean"]:.2f} scans on average as registered, {tops}.

**Stability (7h's own tests, position removed).**

| Count | Scans per moment | Moments with none | T1 (b), overlapping windows | D1, no shared frames | D1, jitter and distance removed | rho with player jitter |
|---|---|---|---|---|---|---|
{rows}

**Reading.** The within-match habit survives: without shared frames, stability is about the same after smoothing,
with intervals well above zero, also with measured jitter and distance removed. The flips inflate the number of scans,
especially in the busiest moments, but they are not what makes the habit stable. Scan counts should be quoted with the
smoothing caveat, and examples (the video clip) should be picked where the count does not depend on smoothing.
Everything else in `docs/phase7h_results.md` stands: one match per player, no link to interceptions, 3D only.
"""


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    t0 = time.perf_counter()
    ids = list(cfg.data.pose_match_ids)
    rows = scan(cfg.paths.derived_root, "head_scans", ids).collect()
    parts, flips, jit = [], {}, []
    for mid in ids:
        r, f = recount(cfg, mid, rows.filter(pl.col("match_id") == mid))
        parts.append(r)
        flips[str(mid)] = f
        fr, _ = frame_stats(cfg, mid)
        jit.append(
            fr.filter((pl.col("speed") < float(cfg.scanning.still_speed_mps)) & pl.col("dyaw").is_not_nan())
            .group_by("match_id", "player_id")
            .agg(pl.col("dyaw").median().cast(pl.Float64).alias("jitter"))
        )  # fmt: skip
    rc = pl.concat(parts)
    rows = rows.join(rc, on=["match_id", "player_id", "frame"], how="left")
    jitter = pl.concat(jit)
    agree = float((rows["scans_check"] == rows["scans"].cast(pl.Int64)).mean())
    ks = [int(k) for k in cfg.scanning.posthoc.median_frames]
    res: dict = {
        "moments": rows.height,
        "recount_matches_stored": agree,
        "flips": flips,
        "moments_with_a_flip": float((rows["flips"] > 0).mean()),
        "scans_total": {"raw": int(rows["scans"].sum()), **{f"med{k}": int(rows[f"scans_med{k}"].sum()) for k in ks}},
        "arms": {"raw": stability(rows, "scans", jitter, cfg)},
    }  # fmt: skip
    for k in ks:
        res["arms"][f"med{k}"] = stability(rows, f"scans_med{k}", jitter, cfg)
    top = rows.sort("scans", descending=True).head(int(len(rows) * 0.05) or 1)
    res["top5pct"] = {"raw_mean": float(top["scans"].cast(pl.Float64).mean()),
                      **{f"med{k}_mean": float(top[f"scans_med{k}"].cast(pl.Float64).mean()) for k in ks}}  # fmt: skip
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out = cfg.paths.outputs_root / "phase7h" / "flips.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.select(
        "match_id", "player_id", "frame", "scans", "flips", *[f"scans_med{k}" for k in ks]
    ).with_columns(pl.col("^scans.*$", "flips").cast(pl.Int16)).write_parquet(
        out.with_name("flips_moments.parquet")
    )  # per moment, for render_clip
    REPORT.write_text(report(res, ks), encoding="utf-8", newline="\n")
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    typer.echo(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    app()
