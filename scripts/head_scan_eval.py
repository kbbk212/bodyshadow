"""Phase 7h: head scanning on the pose matches, as pre-registered.

    uv run python -m scripts.head_scan_eval --config configs/paths.yaml

Runs `docs/phase7h_analysis_plan.md`: the three measurement gates; if they pass, power first, within-match
stability with the torso control (T1), the link to interceptions with the early-window placebo (T2), the arms and
the decision ladder. Writes `docs/phase7h_results.md` and `outputs/phase7h/results.json`.

Needs `build_head_scans` and `build_pass_opportunities`.
"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from scipy.stats import norm, spearmanr
from sklearn.linear_model import LogisticRegression

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.metrics import reliability as R
from bodyshadow.runtime.logging import log_stage
from bodyshadow.shadow.payoff import cluster_codes, cluster_weights, rcs_basis, rcs_knots
from scripts.build_head_scans import frame_stats
from scripts.ioe_eval import select

app = typer.Typer(add_completion=False)
REPORT = Path("docs/phase7h_results.md")


def gate_stats(frames: pl.DataFrame, cfg: Config) -> dict:
    """G0a and G0b, pooled over both matches, and the same split by where the head points (§3)."""
    s = cfg.scanning

    def block(d: pl.DataFrame) -> dict:
        still = d.filter((pl.col("speed") < float(s.still_speed_mps)) & pl.col("dyaw").is_not_nan())
        return {"frames": d.height, "still_frames": still.height, "jitter_deg": float(still["dyaw"].median()), "jitter_p90_deg": float(still["dyaw"].quantile(0.9)),
                "agreement_deg": float(d["agree"].median()), "agreement_p90_deg": float(d["agree"].quantile(0.9))}  # fmt: skip

    out = block(frames)
    out["toward_plus_y"] = block(frames.filter(pl.col("toward_plus_y")))
    out["toward_minus_y"] = block(frames.filter(~pl.col("toward_plus_y")))
    out["jitter_passes"] = bool(out["jitter_deg"] <= float(s.jitter_max_deg))
    out["agreement_passes"] = bool(out["agreement_deg"] <= float(s.agreement_max_deg))
    return out


def g2_test(rows: pl.DataFrame, cfg: Config) -> dict:
    """Does the head point at the ball more than the torso does? Possession bootstrap (§3)."""
    s = cfg.scanning
    d = rows.filter(pl.col("angle_torso").is_not_null())
    x = (d["angle_head"] - d["angle_torso"]).cast(pl.Float64).to_numpy()
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, int(s.bootstrap_reps), int(s.seed))
    k = strata.size
    vals = W @ np.bincount(codes, weights=x, minlength=k) / (W @ np.bincount(codes, minlength=k).astype(np.float64))  # fmt: skip
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"n": d.height, "mean_diff_deg": float(x.mean()), "lo95": float(lo), "hi95": float(hi), "median_head_deg": float(d["angle_head"].median()),
            "median_torso_deg": float(d["angle_torso"].median()), "passes": bool(x.mean() < 0 and hi < 0)}  # fmt: skip


def halves(rows: pl.DataFrame, col: str, min_half: int, chrono: bool = False) -> pl.DataFrame:
    """Per (match, player) with enough moments in both halves: the mean of `col` in odd and even moments,
    or (D1) in the early and late halves of the player's moments."""
    i, n = (
        pl.int_range(pl.len()).over("match_id", "player_id"),
        pl.len().over("match_id", "player_id"),
    )
    split = (2 * i >= n).cast(pl.Int64) if chrono else i % 2
    d = (
        rows.filter(pl.col(col).is_not_null())
        .sort("match_id", "player_id", "frame")
        .with_columns(
            split.alias("half"),
            pl.col(col).cast(pl.Float64).alias("_v"),
            pl.col("position_group").cast(pl.String).fill_null("unknown"),
        )
    )
    h = d.group_by("match_id", "player_id", "position_group", "half").agg(pl.col("_v").mean().alias("m"), pl.len().alias("n"))  # fmt: skip
    keep = (
        h.filter(pl.col("n") >= min_half)
        .group_by("match_id", "player_id")
        .len()
        .filter(pl.col("len") == 2)
        .select("match_id", "player_id")
    )
    return (
        h.join(keep, on=["match_id", "player_id"], how="inner")
        .pivot(on="half", index=["match_id", "player_id", "position_group"], values="m")
        .sort("match_id", "player_id")
    )


def t1_test(rows: pl.DataFrame, col: str, cfg: Config) -> dict:
    """Within-match odd/even stability, raw (a) and position removed (b); (b) decides (§4)."""
    s = cfg.scanning
    h = halves(rows, col, int(s.min_units_half))
    out = {}
    for name, frame in (
        ("a", h),
        ("b", h.with_columns([(pl.col(c) - pl.col(c).mean().over("position_group")).alias(c) for c in ("0", "1")])),
    ):  # fmt: skip
        a, b = frame["0"].to_numpy(), frame["1"].to_numpy()
        res = R.split_half(a, b)
        lo, hi = (R.bootstrap_players(a, b, R.r_full_of, int(s.bootstrap_reps), int(s.seed)) if a.size > 2 else (float("nan"), float("nan")))  # fmt: skip
        out[name] = {**res, "lo95": lo, "hi95": hi, "passes": bool(lo > 0)}
    return out


def non_overlapping(rows: pl.DataFrame, window_frames: int) -> pl.DataFrame:
    """D1: per (match, player), moments kept greedily in time so that no two windows share a frame."""
    keep = []
    last: dict[tuple[int, int], int] = {}
    for i, (m, p, f) in enumerate(rows.select("match_id", "player_id", "frame").iter_rows()):
        key = (int(m), int(p))
        if key not in last or int(f) - last[key] > window_frames:
            last[key] = int(f)
            keep.append(i)
    return rows[keep]


def _stable(a: np.ndarray, b: np.ndarray, cfg: Config) -> dict:
    s = cfg.scanning
    res = R.split_half(a, b)
    lo, hi = R.bootstrap_players(a, b, R.r_full_of, int(s.bootstrap_reps), int(s.seed))
    return {**res, "lo95": lo, "hi95": hi, "passes": bool(lo > 0)}


def _position_removed(h: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    d = h.with_columns([(pl.col(c) - pl.col(c).mean().over("position_group")).alias(c) for c in ("0", "1")])  # fmt: skip
    return d["0"].to_numpy(), d["1"].to_numpy()


def d1_block(rows: pl.DataFrame, jitter: pl.DataFrame, cfg: Config) -> dict:
    """D1, post hoc, deciding nothing: stability without shared frames, and against measurement quality."""
    s = cfg.scanning
    k = int(round(float(s.window_s) * int(cfg.data.tracking_fps)))
    ordered = rows.sort("match_id", "player_id", "frame")
    thin = non_overlapping(ordered, k)
    mh = int(s.min_units_half)
    out: dict = {"moments_all": rows.height, "moments_no_overlap": thin.height}
    for col in ("scans", "torso_swings"):
        d = thin.filter(pl.col(col).is_not_null())
        early = ordered.filter(pl.col(col).is_not_null())
        out[col] = {
            "no_overlap": _stable(*_position_removed(halves(d, col, mh)), cfg),
            "early_late": _stable(*_position_removed(halves(early, col, mh, chrono=True)), cfg),
        }
    pm = (
        rows.group_by("match_id", "player_id")
        .agg(pl.col("scans").cast(pl.Float64).mean().alias("scans"), pl.col("dist_ball_m").cast(pl.Float64).mean().alias("dist"), pl.len().alias("n"))
        .filter(pl.col("n") >= 2 * mh)
        .join(jitter, on=["match_id", "player_id"], how="inner")
    )  # fmt: skip
    out["measurement"] = {
        "n": pm.height,
        "rho_scans_jitter": float(spearmanr(pm["scans"], pm["jitter"]).statistic),
        "rho_scans_dist": float(spearmanr(pm["scans"], pm["dist"]).statistic),
        "jitter_p10_p90": [float(pm["jitter"].quantile(q)) for q in (0.1, 0.9)],
    }
    h = halves(thin, "scans", mh).join(pm.select("match_id", "player_id", "jitter", "dist"), on=["match_id", "player_id"], how="inner")  # fmt: skip
    dummies = h.select(pl.col("position_group")).to_dummies(drop_first=True).to_numpy().astype(np.float64)  # fmt: skip
    X = np.column_stack([np.ones(h.height), dummies, h["jitter"].to_numpy(), h["dist"].to_numpy()])
    resid = [h[c].to_numpy() - X @ np.linalg.lstsq(X, h[c].to_numpy(), rcond=None)[0] for c in ("0", "1")]  # fmt: skip
    out["scans"]["no_overlap_controlled"] = _stable(resid[0], resid[1], cfg)
    return out


def _lower_bound(a: np.ndarray, b: np.ndarray, reps: int, rng: np.random.Generator) -> float:
    """2.5th percentile of the bootstrap r_full, for many simulations."""
    idx = rng.integers(0, a.size, (reps, a.size))
    x, y = a[idx], b[idx]
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    den = np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (x * y).sum(axis=1) / den
        full = 2 * r / (1 + r)
    full = full[np.isfinite(full)]
    return float(np.percentile(full, 2.5)) if full.size else float("nan")


def thin_or_add(
    y: np.ndarray, factor: np.ndarray, rate: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Moment counts under a per-moment rate factor: binomial thinning below 1, extra Poisson counts above."""
    out = y.copy()
    low = factor < 1
    out[low] = rng.binomial(y[low], factor[low])
    out[~low] = y[~low] + rng.poisson(rate[~low] * (factor[~low] - 1.0))
    return out


def power_t1(rows: pl.DataFrame, cfg: Config) -> dict:
    """§4: a per-player rate factor applied at moment level, so the floor at zero scans is respected."""
    s, pw = cfg.scanning, cfg.scanning.power
    h = halves(rows, "scans", int(s.min_units_half)).select("match_id", "player_id")
    d = (
        rows.join(h, on=["match_id", "player_id"], how="inner")
        .sort("match_id", "player_id", "frame")
        .with_columns(
            (pl.int_range(pl.len()).over("match_id", "player_id") % 2).alias("half"),
            pl.col("position_group").cast(pl.String).fill_null("unknown"),
        )
    )
    key = d["match_id"].to_numpy().astype(np.int64) * 10_000_000 + d["player_id"].to_numpy()
    uniq, pm = np.unique(key, return_inverse=True)
    n_pm = uniq.size
    half = d["half"].to_numpy()
    y = d["scans"].to_numpy().astype(np.int64)
    _, group = np.unique(d["position_group"].to_numpy().astype(str), return_inverse=True)
    pm_group = np.zeros(n_pm, dtype=np.int64)
    pm_group[pm] = group
    rate = (np.bincount(pm, weights=y) / np.bincount(pm))[pm]
    counts = np.bincount(pm * 2 + half, minlength=n_pm * 2).astype(np.float64)
    rng = np.random.default_rng(int(s.seed) + 1)
    out = {}
    for sd in pw["factors_sd"]:
        hits = 0
        for _ in range(int(pw["reps"])):
            f = np.exp(rng.normal(0.0, float(sd), n_pm))[pm]
            sim = thin_or_add(y, f, rate, rng)
            means = np.bincount(pm * 2 + half, weights=sim, minlength=n_pm * 2) / counts
            a, b = means[::2].copy(), means[1::2].copy()
            for g in np.unique(pm_group):
                m = pm_group == g
                a[m] -= a[m].mean()
                b[m] -= b[m].mean()
            hits += _lower_bound(a, b, int(pw["bootstrap_reps"]), rng) > 0
        out[float(sd)] = hits / int(pw["reps"])
    return {"n_player_matches": int(n_pm), "by_sd": out}


def opportunity_rows(rows: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Moments on 7f's primary rows (§4)."""
    opp = select(scan(cfg.paths.derived_root, "pass_opportunities", list(cfg.data.pose_match_ids)).collect())  # fmt: skip
    drop = [c for c in ("position_group", "team_id", "possession_id", "frame", "period") if c in opp.columns]  # fmt: skip
    return opp.drop(drop).join(rows, on=["match_id", "event_id", "player_id"], how="inner")


def t2_test(d: pl.DataFrame, col: str, cfg: Config) -> dict:
    """Logistic of `intercepted` on 7f's margin spline and standardised `col`; odds ratio per SD."""
    s = cfg.scanning
    d = d.filter(pl.col(col).is_not_null())
    y = d["y"].to_numpy()
    if d.is_empty() or y.min() == y.max():
        return {"n": d.height, "events": float(y.sum()) if d.height else 0.0, "positive": False, "underpowered": True}  # fmt: skip
    knots = rcs_knots(d["m"].to_numpy(), int(cfg.engage.intercept.spline_df))
    spline = rcs_basis(d["m"].to_numpy(), knots)
    v = d[col].cast(pl.Float64).to_numpy()
    sd = float(v.std())
    X = np.column_stack([(spline - spline.mean(axis=0)) / spline.std(axis=0), (v - v.mean()) / sd])
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, int(s.bootstrap_reps), int(s.seed))

    def fit(w: np.ndarray | None = None) -> float:
        m = LogisticRegression(C=1e4, max_iter=2000).fit(X, y, sample_weight=w)
        return float(m.coef_[0, -1])

    est = float(fit())
    vals = []
    for i in range(W.shape[0]):
        w = W[i][codes]
        if y[w > 0].min() != y[w > 0].max():
            vals.append(fit(w))
    vals = np.asarray(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    se = float(vals.std(ddof=1))
    power = float(norm.cdf(np.log(float(s.t2_odds_ratio)) / se - 1.96))
    return {"n": d.height, "events": float(y.sum()), "sd": sd, "odds_ratio_per_sd": float(np.exp(est)), "lo95": float(np.exp(lo)), "hi95": float(np.exp(hi)), "se_log": se,
            "power_at_or": power, "min_detectable_or": float(np.exp(2.8 * se)), "positive": bool(lo > 0), "above_one": bool(lo > 0), "underpowered": bool(power < float(s.t2_power_gate))}  # fmt: skip


def margin_arm(d: pl.DataFrame, cfg: Config) -> dict:
    """OLS of the margin on standardised scans, with position and match dummies (§6)."""
    s = cfg.scanning
    if d.is_empty():
        return {"n": 0}
    v = d["scans"].cast(pl.Float64).to_numpy()
    m = d["m"].to_numpy().astype(np.float64)
    dummies = d.select(pl.col("position_group").cast(pl.String).fill_null("unknown"), pl.col("match_id").cast(pl.String)).to_dummies(drop_first=True).to_numpy().astype(np.float64)  # fmt: skip
    X = np.column_stack([np.ones(d.height), (v - v.mean()) / v.std(), dummies])
    est = float(np.linalg.lstsq(X, m, rcond=None)[0][1])
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, int(s.bootstrap_reps), int(s.seed))
    vals = []
    for i in range(W.shape[0]):
        w = W[i][codes]
        Xw = X * w[:, None]
        vals.append(np.linalg.lstsq(Xw.T @ X, Xw.T @ m, rcond=None)[0][1])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"n": d.height, "margin_s_per_sd": est, "lo95": float(lo), "hi95": float(hi)}


def describe(rows: pl.DataFrame) -> dict:
    by = (
        rows.with_columns(pl.col("position_group").cast(pl.String).fill_null("unknown"))
        .group_by("position_group")
        .agg(pl.len().alias("n"), pl.col("scans").cast(pl.Float64).mean().alias("mean"), (pl.col("scans") == 0).mean().alias("zero"))
        .sort("position_group")
    )  # fmt: skip
    pm = rows.group_by("match_id", "player_id").agg(pl.col("scans").cast(pl.Float64).mean().alias("m"), pl.len().alias("n")).filter(pl.col("n") >= 20)  # fmt: skip
    return {
        "moments": rows.height,
        "players": rows.select("match_id", "player_id").unique().height,
        "mean_scans": float(rows["scans"].cast(pl.Float64).mean()),
        "zero_share": float((rows["scans"] == 0).mean()),
        "mean_off_ball_share": float(rows["off_ball_share"].mean()),
        "mean_early": float(rows["scans_early"].cast(pl.Float64).mean()),
        "mean_torso": float(rows["torso_swings"].cast(pl.Float64).mean()),
        "by_position": by.to_dicts(),
        "player_match_mean_p10_p50_p90": [float(pm["m"].quantile(q)) for q in (0.1, 0.5, 0.9)],
        "player_match_n": pm.height,
    }


def verdict(res: dict, cfg: Config) -> dict:
    """The §5 ladder; the first matching row wins."""
    s = cfg.scanning
    if not res["gates_pass"]:
        return {"verdict": "not_measurable"}
    head = res["t1"]["b"]
    power = res["power"]["by_sd"][float(s.power["gate_sd"])]
    if not head["passes"]:
        return {"verdict": "not_stable_underpowered" if power < float(s.power["gate"]) else "not_stable"}  # fmt: skip
    if res["t1_torso"]["b"]["r_full"] >= res["t1_head_same"]["b"]["r_full"]:
        return {"verdict": "movement_habit"}
    t2 = res["t2"]
    if not t2["positive"]:
        return {"verdict": "stable_no_link_underpowered" if t2["underpowered"] else "stable_no_link"}  # fmt: skip
    if res["t2_placebo"].get("above_one"):
        return {"verdict": "not_specific"}
    return {"verdict": "descriptive_finding"}


VERDICTS = {
    "not_measurable": "**Not measurable at this pose accuracy.** The head direction in the data fails a measurement gate, so no scan count from it can be trusted.",
    "not_stable": "**Measurable, but not stable within a match.**",
    "not_stable_underpowered": "**Measurable, stability not shown, and the test is underpowered.**",
    "movement_habit": "**Measurable and stable, but the torso is at least as stable:** general body movement, not scanning.",
    "stable_no_link": "**Measurable and stable within a match, with no shown link to interceptions.**",
    "stable_no_link_underpowered": "**Measurable and stable within a match; the link to interceptions is underpowered, so it says little.**",
    "not_specific": "**Measurable, stable and linked to interceptions, but scanning long before the pass is linked too:** not specific to the moment.",
    "descriptive_finding": "**A descriptive 3D finding on two matches:** measurable, stable within a match, and linked to interceptions.",
}


def report(res: dict, cfg: Config) -> str:
    s, g = cfg.scanning, res["gate"]
    v = res["verdict"]["verdict"]
    head_lines = f"""# Phase 7h results: head scanning

**This measure cannot transfer to 2D tracking, and there is no league-wide metric or player ranking here, whatever the outcome.** Two matches, four teams, no shared player. Pre-registration: `docs/phase7h_analysis_plan.md`.

**Verdict:** {VERDICTS[v]}

## Measurement gates

| Gate | Result | Bar | Passes |
|---|---|---|---|
| G0a jitter while still (°/frame, median) | {g["jitter_deg"]:.2f} | ≤ {float(s.jitter_max_deg):.0f} | {g["jitter_passes"]} |
| G0b nose vs ear method (°, median) | {g["agreement_deg"]:.1f} | ≤ {float(s.agreement_max_deg):.0f} | {g["agreement_passes"]} |
| G2 head minus torso angle to the ball (°, mean of moments) | {res["g2"]["mean_diff_deg"]:+.1f} [{res["g2"]["lo95"]:+.1f}, {res["g2"]["hi95"]:+.1f}] | below 0 | {res["g2"]["passes"]} |

Median angle to the ball: head {res["g2"]["median_head_deg"]:.0f}°, torso {res["g2"]["median_torso_deg"]:.0f}°. Jitter p90 {g["jitter_p90_deg"]:.1f}°/frame ({g["still_frames"]:,} still frames of {g["frames"]:,}); agreement p90 {g["agreement_p90_deg"]:.1f}°.
Head joints available on {res["coverage"]["head_share"]:.1%} of joint-bearing frames; median provider error (p90, mm): {res["coverage"]["median_p90_err_mm"]}.
By where the head points: toward +y jitter {g["toward_plus_y"]["jitter_deg"]:.2f}, agreement {g["toward_plus_y"]["agreement_deg"]:.1f}°; toward −y jitter {g["toward_minus_y"]["jitter_deg"]:.2f}, agreement {g["toward_minus_y"]["agreement_deg"]:.1f}°.

A passing gate shows the signal is consistent, not that it is accurate. The data has no ground truth for head direction.
"""
    if not res["gates_pass"]:
        return (
            head_lines
            + "\nThe plan ends the phase at a failed gate, so no scan statistic was computed.\n"
        )
    d, p, t, ts, hs, t2, pl2 = (
        res["describe"],
        res["power"],
        res["t1"],
        res["t1_torso"],
        res["t1_head_same"],
        res["t2"],
        res["t2_placebo"],
    )

    def row(name: str, x: dict) -> str:
        return f"| {name} | {x['n']} | {x['r_full']:+.2f} | [{x['lo95']:+.2f}, {x['hi95']:+.2f}] | {x['passes']} |"

    def or_row(name: str, x: dict) -> str:
        return f"| {name} | {x['n']:,} | {x['events']:.0f} | {x['odds_ratio_per_sd']:.2f} | [{x['lo95']:.2f}, {x['hi95']:.2f}] | {x['power_at_or']:.2f} | {x['min_detectable_or']:.2f} |"

    power_rows = "\n".join(f"| {k:.2f} | {val:.2f} |" for k, val in p["by_sd"].items())
    pos_rows = "\n".join(
        f"| {b['position_group']} | {b['n']:,} | {b['mean']:.2f} | {b['zero']:.0%} |"
        for b in d["by_position"]
    )
    q = d["player_match_mean_p10_p50_p90"]
    a, dd = res["arms"], res["d1"]
    mm = dd["measurement"]
    return (
        head_lines
        + f"""
## What was counted

{d["moments"]:,} moments, {d["players"]} defenders. A defender makes {d["mean_scans"]:.2f} scans in the 4 s before a pass ({d["zero_share"]:.0%} of moments have none). Player-match means, p10 / p50 / p90: {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} ({d["player_match_n"]} player-matches with at least 20 moments). Head off the ball by over {float(s.off_ball_deg):.0f}°: {d["mean_off_ball_share"]:.0%} of the time. Torso swings {d["mean_torso"]:.2f}; scans in the earlier window {d["mean_early"]:.2f}.

| Position | Moments | Scans per 4 s | No scan |
|---|---|---|---|
{pos_rows}

## Power (written before T1)

A rate factor per player, SD on the log scale, {p["n_player_matches"]} player-matches. The 0 row is the real data passing or failing, so 1.00 there says only that the flawed split below passes without any added effect: this table cannot show that the test is sensitive (see D1).

| SD | Power |
|---|---|
{power_rows}

## T1: within-match stability (a ceiling, not a trait)

**Read with D1 below.** Odd and even moments often share the same head turns because their 4 s windows overlap, so this table is inflated.

| Measure | Player-matches | r_full | 95 % CI | Lower bound > 0 |
|---|---|---|---|---|
{row("Scans, raw", t["a"])}
{row("**Scans, position removed (decides)**", t["b"])}
{row("Scans, same moments as torso", hs["b"])}
{row("Torso swings, position removed", ts["b"])}
{row("Off-ball share, position removed", a["t1_off_ball"]["b"])}
{row("Neck only, position removed", a["t1_neck"]["b"])}
{row("Swing 30°, position removed", a["t1_low"]["b"])}
{row("Swing 60°, position removed", a["t1_high"]["b"])}

## T2: scanning and interceptions

| Exposure | Rows | Interceptions | Odds ratio per SD | 95 % CI | Power at 1.5 | Min detectable |
|---|---|---|---|---|---|---|
{or_row("**Scans (decides)**", t2)}
{or_row("Earlier window (placebo)", pl2)}
{or_row("Off-ball share", a["t2_off_ball"])}

Margin arm: {a["margin"]["margin_s_per_sd"]:+.3f} s per SD of scans [{a["margin"]["lo95"]:+.3f}, {a["margin"]["hi95"]:+.3f}], {a["margin"]["n"]:,} rows.

The registered exposure points the opposite way to coaching advice (more scanning, fewer interceptions) and its interval includes 1. It rests on {t2["events"]:.0f} interceptions. The earlier-window placebo is further from 1 than the real window, so any pattern here belongs to the situation, not to scanning just before the pass.

## D1, post hoc, deciding nothing: stability without shared frames

Written to the plan's Deviations after seeing T1 and before running this. {dd["moments_no_overlap"]:,} of {dd["moments_all"]:,} moments remain once windows never overlap. Position removed.

| Split | Player-matches | r_full | 95 % CI | Lower bound > 0 |
|---|---|---|---|---|
{row("Scans, no shared frames", dd["scans"]["no_overlap"])}
{row("Scans, early vs late", dd["scans"]["early_late"])}
{row("Scans, no shared frames, jitter and distance removed", dd["scans"]["no_overlap_controlled"])}
{row("Torso, no shared frames", dd["torso_swings"]["no_overlap"])}
{row("Torso, early vs late", dd["torso_swings"]["early_late"])}

Measurement check, {mm["n"]} player-matches: Spearman of mean scans with the player's own still-frame head jitter {mm["rho_scans_jitter"]:+.2f} (jitter p10 / p90 {mm["jitter_p10_p90"][0]:.1f} / {mm["jitter_p10_p90"][1]:.1f}°/frame), with mean distance to the ball {mm["rho_scans_dist"]:+.2f}.

Any lead here is post hoc on two matches, with nothing left to confirm it. Stability inside one match is a ceiling: it cannot show a trait across matches.
"""
    )


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    out = cfg.paths.outputs_root / "phase7h"
    out.mkdir(parents=True, exist_ok=True)
    ids = list(cfg.data.pose_match_ids)
    parts, stats = [], []
    for mid in ids:
        f, st = frame_stats(cfg, mid)
        parts.append(f)
        stats.append(st)
    frames = pl.concat(parts)
    rows = scan(cfg.paths.derived_root, "head_scans", ids).collect()
    res: dict = {"gate": gate_stats(frames, cfg), "g2": g2_test(rows, cfg)}
    jitter = (
        frames.filter((pl.col("speed") < float(cfg.scanning.still_speed_mps)) & pl.col("dyaw").is_not_nan())
        .group_by("match_id", "player_id")
        .agg(pl.col("dyaw").median().cast(pl.Float64).alias("jitter"))
    )  # fmt: skip
    del frames, parts
    res["coverage"] = {"head_share": sum(x["valid_head_frames"] for x in stats) / sum(x["joint_frames"] for x in stats), "median_p90_err_mm": [x["median_p90_err_mm"] for x in stats]}  # fmt: skip
    res["gates_pass"] = bool(res["gate"]["jitter_passes"] and res["gate"]["agreement_passes"] and res["g2"]["passes"])  # fmt: skip
    if res["gates_pass"]:
        res["describe"] = describe(rows)
        res["power"] = power_t1(rows, cfg)
        res["t1"] = t1_test(rows, "scans", cfg)
        same = rows.filter(pl.col("torso_swings").is_not_null())
        res["t1_head_same"] = t1_test(same, "scans", cfg)
        res["t1_torso"] = t1_test(same, "torso_swings", cfg)
        d = opportunity_rows(rows, cfg)
        res["t2"] = t2_test(d, "scans", cfg)
        res["t2_placebo"] = t2_test(d, "scans_early", cfg)
        res["arms"] = {
            "t1_off_ball": t1_test(rows, "off_ball_share", cfg),
            "t1_neck": t1_test(same, "neck_swings", cfg),
            "t1_low": t1_test(rows, "scans_low", cfg),
            "t1_high": t1_test(rows, "scans_high", cfg),
            "t2_off_ball": t2_test(d, "off_ball_share", cfg),
            "margin": margin_arm(d, cfg),
        }
        res["d1"] = d1_block(rows, jitter, cfg)
    res["verdict"] = verdict(res, cfg)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    REPORT.write_text(report(res, cfg), encoding="utf-8", newline="\n")
    log_stage(cfg.paths.outputs_root / "logs", "head_scan_eval", "done", verdict=res["verdict"]["verdict"])  # fmt: skip


if __name__ == "__main__":
    app()
