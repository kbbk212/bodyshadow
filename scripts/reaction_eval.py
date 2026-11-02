"""Phase 7g: reaction speed as a defender trait, as pre-registered.

    uv run python -m scripts.reaction_eval --config configs/paths.yaml

Runs `docs/phase7g_analysis_plan.md`: power first; the pre-pass placebo gate (G1); validation against the
body (G0, wording only); the across-match test on the median latency and on the placebo (T1); the link to
winning the ball in held-out matches (T2); the descriptive block, the arms and the decision ladder. Writes
`docs/phase7g_results.md`, `docs/figures/phase7g_*.png` and `outputs/phase7g/`.

Needs `build_reactions`, and the player tables of `ioe_eval`, `pcoe_eval`, `facing_eval` and `space_eval`.
"""

import json
from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.metrics import reliability as R  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow import payoff  # noqa: E402
from bodyshadow.shadow.payoff import (  # noqa: E402
    cluster_codes,
    cluster_weights,
    rcs_basis,
    rcs_knots,
)
from scripts.facing_eval import _json  # noqa: E402
from scripts.ioe_eval import select, t1  # noqa: E402
from scripts.pcoe_eval import habit_overlap, icc_block, positions  # noqa: E402
from scripts.validate import (  # noqa: E402
    INK,
    INK_2,
    LEAGUE_C,
    MUTED,
    SURFACE,
    match_order,
    md,
    style,
)

app = typer.Typer(add_completion=False)
REPORT = Path("docs/phase7g_results.md")
FIG_CURVE = Path("docs/figures/phase7g_onset.png")
FIG_TRAIT = Path("docs/figures/phase7g_trait.png")
VARIANTS = ("a", "b", "c")
LABELS = {"a": "raw", "b": "position removed", "c": "position + team-match removed"}
PLACEBO_C = "#B8622F"
EPS = 1e-6
CAPPED_SHIFTS_S = (0.1, 0.25)  # D1: SD of the player effect, seconds, applied before the cap


def player_medians(
    rows: pl.DataFrame, col: str, min_moments: int, stat: str = "median"
) -> pl.DataFrame:
    """Per qualifying (match, player): n, the latency statistic and the three variants (§5, C4, D1)."""
    d = rows.filter(pl.col(col).is_not_null()).with_columns(
        pl.col(col).cast(pl.Float64).alias("_v")
    )
    team = d.group_by("match_id", "team_id").agg(getattr(pl.col("_v"), stat)().alias("team_mean"))
    pm = (
        d.group_by("match_id", "player_id")
        .agg(
            pl.len().alias("n"),
            getattr(pl.col("_v"), stat)().alias("a"),
            pl.col("team_id").first(),
            pl.col("position_group")
            .cast(pl.String)
            .fill_null("unknown")
            .mode()
            .first()
            .alias("position_group"),
        )
        .filter(pl.col("n") >= min_moments)
        .join(team, on=["match_id", "team_id"], how="left")
    )

    def centred(c: str) -> pl.Expr:
        w = pl.col("n")
        return pl.col(c) - (pl.col(c) * w).sum().over("position_group") / w.sum().over(
            "position_group"
        )

    return (
        pm.with_columns((pl.col("a") - pl.col("team_mean")).alias("_c"))
        .with_columns(centred("a").alias("b"), centred("_c").alias("c"))
        .drop("_c")
        .sort("match_id", "player_id")
    )


def g1_test(rows: pl.DataFrame, reps: int, seed: int) -> dict:
    """Share with an onset, real vs placebo, on the same moments (§4, C2)."""
    d = rows.filter(pl.col("latency_pre_s").is_not_null())
    real = (~d["censored"]).cast(pl.Float64).to_numpy()
    pre = (~d["censored_pre"]).cast(pl.Float64).to_numpy()
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, reps, seed)
    k = strata.size
    n = W @ np.bincount(codes, minlength=k).astype(np.float64)
    diff = W @ np.bincount(codes, weights=real - pre, minlength=k) / n
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "n": d.height, "share_real": float(real.mean()), "share_placebo": float(pre.mean()), "diff": float((real - pre).mean()),
        "lo95": float(lo), "hi95": float(hi), "passes": bool(lo > 0),
        "median_real": float(d["latency_s"].median()), "median_placebo": float(d["latency_pre_s"].median()),
    }  # fmt: skip


def g0_test(rows: pl.DataFrame, cfg: Config) -> dict:
    """3D onset vs 2D latency on the pose matches (§4, C3)."""
    r = cfg.reaction
    d = rows.filter(pl.col("latency_3d_s").is_not_null())
    if d.is_empty():
        return {"n": 0, "passes": False}
    x, y = d["latency_s"].cast(pl.Float64).to_numpy(), d["latency_3d_s"].cast(pl.Float64).to_numpy()
    rho = float(spearmanr(x, y).statistic)
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, int(r.bootstrap_reps), int(r.seed))
    vals = np.empty(W.shape[0])
    for i in range(W.shape[0]):
        idx = np.repeat(np.arange(d.height), W[i][codes].astype(np.int64))
        vals[i] = np.corrcoef(rankdata(x[idx]), rankdata(y[idx]))[0, 1]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    both = d.filter(~pl.col("censored") & ~pl.col("censored_3d"))
    return {
        "n": d.height, "rho": rho, "lo95": float(lo), "hi95": float(hi),
        "passes": bool(rho >= float(r.g0_min_rho) and lo > float(r.g0_min_lo)),
        "median_2d": float(d["latency_s"].median()), "median_3d": float(d["latency_3d_s"].median()),
        "median_difference": float(np.median(x - y)), "censored_2d": float(d["censored"].mean()), "censored_3d": float(d["censored_3d"].mean()),
        "n_both_onset": both.height,
        "rho_both_onset": float(spearmanr(both["latency_s"], both["latency_3d_s"]).statistic) if both.height > 2 else float("nan"),
        "median_difference_both_onset": float((both["latency_s"] - both["latency_3d_s"]).median()) if both.height else float("nan"),
    }  # fmt: skip


def power_t1(pm: pl.DataFrame, cfg: Config, order: dict) -> dict:
    pw = cfg.reaction.power
    rng = np.random.default_rng(int(cfg.reaction.seed) + 1)
    sd = float(pm["b"].std())
    uniq, codes = np.unique(pm["player_id"].to_numpy(), return_inverse=True)
    out = {}
    for s in pw["shifts_sd"]:
        hits = 0
        for _ in range(int(pw["reps"])):
            u = rng.normal(0.0, float(s) * sd, uniq.size)[codes]
            sim = pm.with_columns((pl.col("b") + pl.Series(u)).alias("b"))
            hits += t1(sim, cfg, order, "b", int(pw["bootstrap_reps"]), 0)["passes"]
        out[float(s)] = hits / int(pw["reps"])
    return out


def other_match_latency(
    rows: pl.DataFrame, col: str, outcome: pl.DataFrame, min_moments: int, stat: str = "median"
) -> pl.DataFrame:
    """For each outcome row (match, player, position_group, value): the latency statistic over the player's
    moments from their other qualifying matches. Rows with no other qualifying match are dropped (C6)."""
    d = rows.filter(pl.col(col).is_not_null())
    keep = (
        d.group_by("match_id", "player_id")
        .len()
        .filter(pl.col("len") >= min_moments)
        .select("match_id", "player_id")
    )
    d = d.join(keep, on=["match_id", "player_id"], how="inner")
    by: dict[int, list[tuple[int, np.ndarray]]] = {}
    for (m, p), g in d.group_by(["match_id", "player_id"]):
        by.setdefault(int(p), []).append((int(m), g[col].cast(pl.Float64).to_numpy()))
    out = []
    for m, p, group, v in outcome.select(
        "match_id", "player_id", "position_group", "value"
    ).iter_rows():
        other = [a for mm, a in by.get(int(p), []) if mm != int(m)]
        if other:
            out.append(
                (int(m), int(p), group, float(v), float(getattr(np, stat)(np.concatenate(other))))
            )
    return pl.DataFrame(
        out,
        schema={
            "match_id": pl.Int32,
            "player_id": pl.Int32,
            "position_group": pl.String,
            "value": pl.Float64,
            "latency": pl.Float64,
        },
        orient="row",
    )


def t2_test(rows: pl.DataFrame, outcome: pl.DataFrame, cfg: Config, stat: str = "median") -> dict:
    """Latency from other matches vs the held-out match's outcome, both centred on position group."""
    r = cfg.reaction
    d = other_match_latency(rows, "latency_s", outcome, int(r.min_moments), stat).with_columns(
        (pl.col("latency") - pl.col("latency").mean().over("position_group")).alias("x"),
        (pl.col("value") - pl.col("value").mean().over("position_group")).alias("y"),
    )
    x, y = d["x"].to_numpy(), d["y"].to_numpy()
    uniq, codes = np.unique(d["player_id"].to_numpy(), return_inverse=True)
    members = [np.flatnonzero(codes == i) for i in range(uniq.size)]
    rng = np.random.default_rng(int(r.seed))
    vals = []
    for _ in range(int(r.bootstrap_reps)):
        i = np.concatenate([members[j] for j in rng.integers(0, uniq.size, uniq.size)])
        vals.append(np.corrcoef(x[i], y[i])[0, 1])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    est = float(np.corrcoef(x, y)[0, 1])
    return {
        "r": est,
        "lo95": float(lo),
        "hi95": float(hi),
        "n_rows": d.height,
        "n_players": int(uniq.size),
        "mdc": payoff.h2_mdc(int(uniq.size)),
    }


def moment_logistic(rows: pl.DataFrame, cfg: Config) -> dict:
    """§5 descriptive, C7: mechanically inflated, since an interceptor has to move toward the ball."""
    opp = select(scan(cfg.paths.derived_root, "pass_opportunities").collect())
    d = opp.select("match_id", "event_id", "player_id", "m", "y").join(
        rows.select("match_id", "event_id", "player_id", "latency_s"),
        on=["match_id", "event_id", "player_id"],
        how="inner",
    )
    y = d["y"].to_numpy()
    if d.is_empty() or y.min() == y.max():
        return {"n": d.height, "events": float(y.sum()) if d.height else 0.0}
    knots = rcs_knots(d["m"].to_numpy(), int(cfg.engage.intercept.spline_df))
    lat = d["latency_s"].cast(pl.Float64).to_numpy()
    X = np.column_stack([rcs_basis(d["m"].to_numpy(), knots), lat])
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1e4, max_iter=5000).fit(sc.transform(X), y)
    beta = float(m.coef_[0, -1] / sc.scale_[-1])
    return {
        "n": d.height,
        "events": float(y.sum()),
        "odds_ratio_per_0_5s": float(np.exp(0.5 * beta)),
    }


def within_match_split(rows: pl.DataFrame, col: str, cfg: Config) -> dict:
    """Odd vs even moments inside a match, position removed: a ceiling, not a trait (§7)."""
    r = cfg.reaction
    d = (
        rows.filter(pl.col(col).is_not_null())
        .sort("match_id", "player_id", "frame")
        .with_columns(
            (pl.int_range(pl.len()).over("match_id", "player_id") % 2).alias("half"),
            pl.col(col).cast(pl.Float64).alias("_v"),
            pl.col("position_group").cast(pl.String).fill_null("unknown"),
        )
    )
    keep = (
        d.group_by("match_id", "player_id")
        .len()
        .filter(pl.col("len") >= int(r.min_moments))
        .select("match_id", "player_id")
    )
    h = (
        d.join(keep, on=["match_id", "player_id"], how="inner")
        .group_by("match_id", "player_id", "position_group", "half")
        .agg(pl.col("_v").median().alias("m"))
        .pivot(on="half", index=["match_id", "player_id", "position_group"], values="m")
        .with_columns(
            [(pl.col(c) - pl.col(c).mean().over("position_group")).alias(c) for c in ("0", "1")]
        )
    )
    a, b = h["0"].to_numpy(), h["1"].to_numpy()
    res = R.split_half(a, b)
    lo, hi = (
        R.bootstrap_players(a, b, R.r_full_of, int(r.bootstrap_reps), int(r.seed))
        if a.size > 2
        else (float("nan"), float("nan"))
    )
    return {**res, "lo95": lo, "hi95": hi}


def overlap(pm: pl.DataFrame, cfg: Config) -> dict:
    def pmean(d: pl.DataFrame) -> pl.DataFrame:
        return d.group_by("player_id").agg(
            ((pl.col("b") * pl.col("n")).sum() / pl.col("n").sum()).alias("v")
        )

    me, out = pmean(pm), {}
    for name, phase in (("pcoe", "phase7e"), ("ioe", "phase7f"), ("space_value", "phase7i")):
        other = pl.read_parquet(cfg.paths.outputs_root / phase / "player_matches.parquet")
        j = me.join(pmean(other), on="player_id")
        out[name] = {"rho": float(spearmanr(j["v"], j["v_right"]).statistic), "n_players": j.height}
    return out


def arm(rows: pl.DataFrame, col: str, cfg: Config, order: dict) -> dict:
    pm = player_medians(rows, col, int(cfg.reaction.min_moments))
    reps = int(cfg.reaction.bootstrap_reps)
    window = float(cfg.reaction.window_s)
    d = rows.filter(pl.col(col).is_not_null())
    return {
        "moments": d.height, "onset_share": float((d[col] < window - EPS).mean()), "player_matches": pm.height,
        "b": t1(pm, cfg, order, "b", reps, 0), "c": t1(pm, cfg, order, "c", reps, 0),
    }  # fmt: skip


def capped_power(
    rows: pl.DataFrame, col: str, stat: str, cfg: Config, order: dict, onset_only: bool = False
) -> dict:
    """D1: the player effect moves each moment's latency and is capped again, so it meets the censoring
    that the pre-registered simulation, which shifts the final values, never sees."""
    pw, window = cfg.reaction.power, float(cfg.reaction.window_s)
    d = rows.filter(pl.col(col).is_not_null())
    base = d[col].cast(pl.Float64).to_numpy()
    uniq, codes = np.unique(d["player_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(int(cfg.reaction.seed) + 2)
    out = {}
    for s in CAPPED_SHIFTS_S:
        hits = 0
        for _ in range(int(pw["reps"])):
            u = rng.normal(0.0, s, uniq.size)[codes]
            if onset_only:
                u = np.where(base < window - EPS, u, 0.0)
            sim = d.with_columns(pl.Series(col, np.clip(base + u, 0.0, window)))
            pm = player_medians(sim, col, int(cfg.reaction.min_moments), stat)
            hits += t1(pm, cfg, order, "b", int(pw["bootstrap_reps"]), 0)["passes"]
        out[s] = hits / int(pw["reps"])
    return out


def d1_block(rows: pl.DataFrame, cfg: Config, order: dict, ioe: pl.DataFrame) -> dict:
    """§8 D1, post hoc, decides nothing: a statistic the cap does not flatten, and the nearby moments."""
    r = cfg.reaction
    reps, min_m = int(r.bootstrap_reps), int(r.min_moments)
    near = rows.filter(pl.col("dist_target_m") <= float(r.near_arm_m))

    def both(d: pl.DataFrame, stat: str) -> dict:
        real, pre = (
            player_medians(d, "latency_s", min_m, stat),
            player_medians(d, "latency_pre_s", min_m, stat),
        )
        return {
            "real": {v: t1(real, cfg, order, v, reps, 0) for v in VARIANTS}, "placebo": {v: t1(pre, cfg, order, v, reps, 0) for v in VARIANTS},
            "at_cap": float((real["a"] >= float(r.window_s) - EPS).mean()), "player_matches": real.height,
        }  # fmt: skip

    return {
        "mean_all": both(rows, "mean"), "median_near": both(near, "median"), "mean_near": both(near, "mean"),
        "g1_near": g1_test(near, reps, int(r.seed)),
        "t2_mean": t2_test(rows, ioe, cfg, "mean"), "t2_mean_near": t2_test(near, ioe, cfg, "mean"),
        "capped_power": {stat: capped_power(rows, "latency_s", stat, cfg, order) for stat in ("median", "mean")},
        "onset_power": {stat: capped_power(rows, "latency_s", stat, cfg, order, onset_only=True) for stat in ("median", "mean")},
    }  # fmt: skip


def verdict(res: dict, cfg: Config) -> dict:
    """The ladder of §6, top to bottom."""
    pw = cfg.reaction.power
    power = res["power"][float(pw["gate_shift_sd"])]
    b, c, pre = res["t1"]["b"], res["t1"]["c"], res["t1_placebo"]["b"]
    powered = power >= float(pw["gate"])
    out = {
        "g1": res["g1"]["passes"],
        "g0": res["g0"]["passes"],
        "t1_b": b["passes"],
        "t1_c": c["passes"],
        "placebo_b": pre["passes"],
        "placebo_r_full": pre["r_full"],
        "t2_positive": res["t2"]["positive"],
        "power_at_gate": power,
        "powered": powered,
    }
    if not res["g1"]["passes"]:
        return {**out, "verdict": "no_reaction_signal"}
    if not b["passes"]:
        return {**out, "verdict": "not_stable" if powered else "not_stable_underpowered"}
    if pre["passes"] and np.isfinite(pre["r_full"]) and pre["r_full"] >= b["r_full"]:
        return {**out, "verdict": "movement_habit"}
    if not c["passes"]:
        return {**out, "verdict": "team_or_player"}
    return {
        **out,
        "verdict": "anticipation_candidate" if res["t2"]["positive"] else "stable_no_payoff",
    }


VERDICTS = {
    "no_reaction_signal": "**No reaction signal in tracking.** A defender is no more likely to start moving toward the ball's destination after the pass than in the same time before it. T1 and T2 below are descriptive.",
    "not_stable": "**Not a stable individual trait at this data scale**, as the ladder words it. The power gate passed, but it does not see the 1.5 s cap, and the test was close to blind to a real difference in reaction speed: see the cap note and D1.",
    "not_stable_underpowered": "**Not shown to be a stable trait, and underpowered.** The test could not have reliably found one of the size the gate asks for.",
    "movement_habit": "**A movement habit, not a reaction.** The measure is as stable before the pass, when there is nothing to react to, as after it.",
    "team_or_player": "**Stable, but not separable from the team's game.** Removing the team's level in the match removes the stability.",
    "stable_no_payoff": "**A stable reaction trait with no shown payoff.** Descriptive, like the Phase 7 habits. No ranking is published.",
    "anticipation_candidate": "**Anticipation candidate.** Proposed to the user; no README or plan change without their decision.",
}


def curve_figure(rows: pl.DataFrame, cfg: Config, path: Path) -> dict:
    d = rows.filter(pl.col("latency_pre_s").is_not_null())
    t = np.linspace(0.0, float(cfg.reaction.window_s) - float(cfg.reaction.hold_s), 61)
    real = np.sort(d.filter(~pl.col("censored"))["latency_s"].to_numpy())
    pre = np.sort(d.filter(~pl.col("censored_pre"))["latency_pre_s"].to_numpy())
    cr, cp = (
        np.searchsorted(real, t, side="right") / d.height,
        np.searchsorted(pre, t, side="right") / d.height,
    )
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.plot(t, 100 * cr, color=LEAGUE_C, linewidth=2, label="After the pass")
    ax.plot(
        t, 100 * cp, color=PLACEBO_C, linewidth=2, linestyle="--", label="Before the pass (placebo)"
    )
    ax.annotate(
        "After the pass",
        (t[48], 100 * cr[48]),
        xytext=(-6, 8),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK,
    )
    ax.annotate(
        "Before the pass",
        (t[48], 100 * cp[48]),
        xytext=(8, -10),
        textcoords="offset points",
        ha="left",
        fontsize=8,
        color=INK,
    )
    ax.set_xlabel("seconds from the start of the window", fontsize=8, color=INK_2)
    ax.set_ylabel("% of moments with an onset so far", fontsize=8, color=INK_2)
    ax.set_title(
        "An onset is only slightly more common after the pass than before it",
        loc="left",
        fontsize=9,
        color=INK,
    )
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK_2)
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return {"t": t.tolist(), "real": cr.tolist(), "placebo": cp.tolist()}


def trait_figure(rows: pl.DataFrame, cfg: Config, order: dict, path: Path) -> None:
    """Median (pre-registered) against mean (D1), each after and before the pass, on shared axes per row."""
    min_m = int(cfg.reaction.min_moments)
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7), dpi=150, sharex="row", sharey="row")
    fig.patch.set_facecolor(SURFACE)
    panels = (
        ("latency_s", "median", "After the pass: median (pre-registered)", LEAGUE_C), ("latency_pre_s", "median", "Before the pass: median", PLACEBO_C),
        ("latency_s", "mean", "After the pass: mean (post hoc)", LEAGUE_C), ("latency_pre_s", "mean", "Before the pass: mean (post hoc)", PLACEBO_C),
    )  # fmt: skip
    for ax, (col, stat, title, colour) in zip(axes.flat, panels, strict=True):
        d = player_medians(rows, col, min_m, stat)
        units = d.select(
            "player_id",
            pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("order"),
            pl.col("b").cast(pl.Float64).alias("value"),
            pl.col("n").cast(pl.Float64).alias("weight"),
        )
        h = R.halves(units, "odd_even", float(cfg.engage.intercept.min_half_opportunities), 2)
        ax.scatter(h["a"], h["b"], s=22, color=colour, edgecolor=SURFACE, linewidth=0.8)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("latency vs position average (s), odd matches", fontsize=8, color=INK_2)
        ax.set_ylabel("even matches", fontsize=8, color=INK_2)
        ax.tick_params(labelbottom=True, labelleft=True)
        style(ax, "both")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def need(x: float) -> str:
    return "never (r ≤ 0)" if not np.isfinite(x) else f"{x:.0f}"


def t1_table(t: dict) -> str:
    rows = [
        {
            "variant": LABELS[v],
            "players": t[v]["n"],
            "r_full": t[v]["r_full"],
            "95 % CI": f"{t[v]['lo95']:+.2f} to {t[v]['hi95']:+.2f}",
            "5th pct": t[v]["p_lo_one_sided"],
            "passes": "yes" if t[v]["passes"] else "no",
            "matches for 0.8": need(t[v]["matches_needed_0_8"]),
        }
        for v in VARIANTS
    ]
    return md(pl.DataFrame(rows), 2)


def report(res: dict, cfg: Config) -> str:
    v, g1, g0, fu = res["verdict"], res["g1"], res["g0"], res["funnel"]
    t2, pc, wm, wm2 = res["t2"], res["t2_pcoe"], res["within_match_3d"], res["within_match_2d"]
    pw = cfg.reaction.power
    power_rows = pl.DataFrame(
        [{"player effect (SD)": k, "power": x} for k, x in res["power"].items()]
    )
    arm_rows = pl.DataFrame([
        {"arm": name, "moments": a["moments"], "onset share": a["onset_share"], "player-matches": a["player_matches"], "r_full (b)": a["b"]["r_full"], "5th pct (b)": a["b"]["p_lo_one_sided"], "r_full (c)": a["c"]["r_full"], "5th pct (c)": a["c"]["p_lo_one_sided"]}
        for name, a in res["arms"].items()
    ])  # fmt: skip
    wording = "validated against the body" if g0["passes"] else "tracking latency, not validated"
    ml = res["moment"]
    ml_line = (
        f"{ml['odds_ratio_per_0_5s']:.2f} odds ratio per 0.5 s later, on {ml['n']:,} moments ({ml['events']:.0f} interceptions)"
        if "odds_ratio_per_0_5s" in ml
        else f"not estimable ({ml['n']} moments)"
    )
    pos = res["positions"]
    ic = res["icc"]["point"]
    icc_txt = (
        ", ".join(
            f"{k} {x:.3f}" for k, x in ic.items() if isinstance(x, float) and "icc" in k.lower()
        )
        or "not estimable"
    )
    d1 = res["d1"]
    cap = res["qualifying"]["at_cap"]

    def d1_row(name: str, key: str) -> dict:
        x = d1[key]
        return {
            "statistic and moments": name, "players": x["real"]["b"]["n"], "player-matches": x["player_matches"], "at the cap": f"{x['at_cap']:.0%}",
            "after, (b)": x["real"]["b"]["r_full"], "5th pct": x["real"]["b"]["p_lo_one_sided"],
            "after, (c)": x["real"]["c"]["r_full"], "5th pct (c)": x["real"]["c"]["p_lo_one_sided"],
            "before, (b)": x["placebo"]["b"]["r_full"], "5th pct (before)": x["placebo"]["b"]["p_lo_one_sided"],
        }  # fmt: skip

    d1_rows = pl.DataFrame(
        [
            d1_row("mean, all moments", "mean_all"),
            d1_row(f"median, within {cfg.reaction.near_arm_m:.0f} m", "median_near"),
            d1_row(f"mean, within {cfg.reaction.near_arm_m:.0f} m", "mean_near"),
        ]
    )
    cp_rows = pl.DataFrame([
        {"player effect SD (s)": k, "every moment, median": d1["capped_power"]["median"][k], "every moment, mean": d1["capped_power"]["mean"][k],
         "only moments with an onset, median": d1["onset_power"]["median"][k], "only moments with an onset, mean": d1["onset_power"]["mean"][k]}
        for k in d1["capped_power"]["median"]
    ])  # fmt: skip
    gn, tm, tn = d1["g1_near"], d1["t2_mean"], d1["t2_mean_near"]
    return f"""# Phase 7g results: reaction speed

Generated by `scripts/reaction_eval.py` from the plan in `docs/phase7g_analysis_plan.md`.

## Verdict

{VERDICTS[v["verdict"]]}

Measure wording under G0: **{wording}**. Power at {pw["gate_shift_sd"]} SD: {v["power_at_gate"]:.2f} (gate {pw["gate"]}).

## The cap: read this with the verdict

{cap:.1%} of player-matches have a median latency at the 1.5 s cap, because most moments have no onset at all. So the pre-registered statistic hardly varies between players: the raw, position-removed and team-removed lines of T1 are close to each other, the 1.5 m/s arm cannot be computed, and T1's interval is wide. The power table below shifts the final values and never meets the cap, so it says nothing about a real difference in reaction speed, which can only move the moments that have an onset: D1 has that simulation. The ladder's result stands as written; section **D1** reports the check this called for.

## Moments

{fu["passes"]:,} kept passes ({fu["geometry_drop"]:,} dropped for no usable path), {fu["defender_frames"]:,} pass-defender pairs: {fu["not_on_pitch"]:,} not on the pitch, {fu["too_far"]:,} further than {cfg.reaction.max_dist_m:.0f} m from the path end, {fu["undetected"]:,} not detected throughout. **{fu["moments"]:,} moments** ({fu["with_placebo"]:,} with a placebo window, {fu["with_3d"]:,} with a 3D reading). {res["qualifying"]["player_matches"]} player-matches have at least {cfg.reaction.min_moments} moments, from {res["qualifying"]["players"]} players ({res["qualifying"]["players_multi"]} with two or more). {res["qualifying"]["at_cap"]:.1%} of those player-matches have a median at the 1.5 s cap.

## Power (written before T1)

{md(power_rows, 2)}
The 0 SD row is the real data passing or failing, not a false-positive rate.

## G1: does a reaction exist?

Onset within the window on the same {g1["n"]:,} moments: **{g1["share_real"]:.1%} after the pass, {g1["share_placebo"]:.1%} before it**; difference {g1["diff"]:+.1%} (95 % CI {g1["lo95"]:+.1%} to {g1["hi95"]:+.1%}). **{"Passes" if g1["passes"] else "Fails"}.** Median latency {g1["median_real"]:.2f} s vs {g1["median_placebo"]:.2f} s.

![Onset after vs before the pass](figures/{FIG_CURVE.name})

## G0: does it match the body? (wording only)

{g0["n"]:,} moments on the pose matches. Spearman {g0["rho"]:.2f} (95 % CI {g0["lo95"]:.2f} to {g0["hi95"]:.2f}); the bar is ≥ {cfg.reaction.g0_min_rho} with a lower bound above {cfg.reaction.g0_min_lo}. **{"Passes" if g0["passes"] else "Fails"}.** Median 2D {g0["median_2d"]:.2f} s, 3D {g0["median_3d"]:.2f} s, median difference {g0["median_difference"]:+.2f} s (2D later when positive). Censored {g0["censored_2d"]:.1%} in 2D, {g0["censored_3d"]:.1%} in 3D. On the {g0["n_both_onset"]:,} moments with both onsets: Spearman {g0["rho_both_onset"]:.2f}, median difference {g0["median_difference_both_onset"]:+.2f} s.

## T1: is it a trait?

After the pass:

{t1_table(res["t1"])}
Before the pass (placebo):

{t1_table(res["t1_placebo"])}
![Odd vs even matches](figures/{FIG_TRAIT.name})

## T2: does it go with winning the ball?

Latency from the player's other matches vs interceptions over expected per 100 opportunities in the held-out match: r = {t2["r"]:+.3f} (95 % CI {t2["lo95"]:+.3f} to {t2["hi95"]:+.3f}), {t2["n_rows"]} rows, {t2["n_players"]} players, smallest detectable |r| {t2["mdc"]:.2f}. **T2 {"positive" if t2["positive"] else "not positive"}.** 7f's outcome is itself noise-dominated, so a null here says little.

PCOE (decides nothing; expected r > 0): r = {pc["r"]:+.3f} (95 % CI {pc["lo95"]:+.3f} to {pc["hi95"]:+.3f}), {pc["n_rows"]} rows.

## Descriptive (never deciding)

- Moment level, mechanically inflated: {ml_line}.
- ICC {icc_txt}. Position ε² {pos["eps2"]:.3f}, weighted means by group: {", ".join(f"{k} {x:.2f}" for k, x in sorted(pos["weighted_mean_by_group"].items()))}.
- Spearman of the position-removed latency with the habits: F {res["habits"]["F"]["rho"]:+.2f}, W {res["habits"]["W"]["rho"]:+.2f}, S {res["habits"]["S"]["rho"]:+.2f}. With 7e {res["overlap"]["pcoe"]["rho"]:+.2f}, 7f {res["overlap"]["ioe"]["rho"]:+.2f}, 7i {res["overlap"]["space_value"]["rho"]:+.2f}.

## Arms (none decides)

{md(arm_rows, 2)}
Within-match split-half on the pose matches, position removed, odd vs even moments, on the same moments: 3D r_full {wm["r_full"]:+.2f} (95 % CI {wm["lo95"]:+.2f} to {wm["hi95"]:+.2f}, {wm["n"]} player-matches); 2D r_full {wm2["r_full"]:+.2f} (95 % CI {wm2["lo95"]:+.2f} to {wm2["hi95"]:+.2f}).

## D1: post hoc, after seeing the cap (decides nothing)

Same T1 rule, with the mean of the capped latency, and on the moments within {cfg.reaction.near_arm_m:.0f} m of the path end. Variant (b) is position removed; (c) also removes the team's level in the match.

{md(d1_rows, 2)}
**Power through the cap.** The player effect moves the latency before the cap. Moving every moment is generous, since it also speeds up moments where the defender never reacted. Moving only the moments with an onset is what a real difference in reaction speed would do:

{md(cp_rows, 2)}
Within {cfg.reaction.near_arm_m:.0f} m, onset after vs before the pass: {gn["share_real"]:.1%} vs {gn["share_placebo"]:.1%}, difference {gn["diff"]:+.1%} (95 % CI {gn["lo95"]:+.1%} to {gn["hi95"]:+.1%}, {gn["n"]:,} moments).

Link to interceptions over expected in held-out matches: mean, all moments r = {tm["r"]:+.3f} (95 % CI {tm["lo95"]:+.3f} to {tm["hi95"]:+.3f}, {tm["n_players"]} players); mean, within {cfg.reaction.near_arm_m:.0f} m r = {tn["r"]:+.3f} (95 % CI {tn["lo95"]:+.3f} to {tn["hi95"]:+.3f}, {tn["n_players"]} players).

## In plain words

**What the pre-registered test says.** {VERDICTS[v["verdict"]]}

**What it is worth.** Little. A defender's typical moment has no onset at all, so nearly every player's median is the same 1.5 s. If players truly differed in reaction speed by 0.1 s or 0.25 s, this test would have noticed only {d1["onset_power"]["median"][0.1]:.0%} or {d1["onset_power"]["median"][0.25]:.0%} of the time. The 1.00 in the power table is not a real answer, because of how that simulation works.

**The better look, chosen after seeing the problem, so it decides nothing.** The mean latency does not have this problem and would have noticed a 0.1 s difference {d1["onset_power"]["mean"][0.1]:.1%} of the time. It finds no stable reaction: a player's odd and even matches agree at only {d1["mean_all"]["real"]["b"]["r_full"]:+.2f}, not clearly above zero. The same measure before the pass, when there is nothing to react to, agrees at {d1["mean_all"]["placebo"]["b"]["r_full"]:+.2f}. So what looks like a personal habit here is how a player moves anyway, not how they respond to a pass.

**Real but small.** Defenders do react: {g1["share_real"]:.1%} start moving after the pass against {g1["share_placebo"]:.1%} before it, and {gn["share_real"]:.1%} against {gn["share_placebo"]:.1%} when within {cfg.reaction.near_arm_m:.0f} m of where the ball is going.

**One weak lead, not a finding.** Within {cfg.reaction.near_arm_m:.0f} m the median agrees at {d1["median_near"]["real"]["b"]["r_full"]:+.2f}, against {d1["median_near"]["placebo"]["b"]["r_full"]:+.2f} before the pass. It rests on {d1["median_near"]["real"]["b"]["n"]} players, {d1["median_near"]["at_cap"]:.0%} of their matches are still at the cap, it falls to {d1["mean_near"]["real"]["b"]["r_full"]:+.2f} with the mean and is not clear of zero once the team is removed, and it shows no link to winning the ball (r = {tn["r"]:+.3f}). It was found after looking, on the same 20 matches, with nothing left to check it on.

**Other limits.** The tracking onset does not match the body well enough (Spearman {g0["rho"]:.2f}, bar {cfg.reaction.g0_min_rho}). The 3D rule itself fires very early (median {g0["median_3d"]:.2f} s) and on {1 - g0["censored_3d"]:.0%} of moments, so it may be catching ordinary movement rather than a reaction. Later onset goes with more interceptions, the opposite of the idea, even though that comparison is tilted in favour of the idea; it decides nothing.
"""


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    r = cfg.reaction
    out = cfg.paths.outputs_root / "phase7g"
    log_dir = cfg.paths.outputs_root / "logs"
    out.mkdir(parents=True, exist_ok=True)
    reps, seed, min_m = int(r.bootstrap_reps), int(r.seed), int(r.min_moments)
    order = match_order(cfg)
    rows = scan(cfg.paths.derived_root, "reactions").collect()
    pm = player_medians(rows, "latency_s", min_m)
    pre = player_medians(rows, "latency_pre_s", min_m)
    pm.write_parquet(out / "player_matches.parquet")
    pre.write_parquet(out / "player_matches_placebo.parquet")
    funnels = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "funnel").glob("*.json"))
    ]
    res: dict = {
        "funnel": {k: sum(f[k] for f in funnels) for k in funnels[0]},
        "qualifying": {
            "player_matches": pm.height, "players": pm["player_id"].n_unique(), "players_multi": int((pm.group_by("player_id").len()["len"] >= 2).sum()),
            "at_cap": float((pm["a"] >= float(r.window_s) - EPS).mean()),
        },
    }  # fmt: skip

    def save() -> None:
        (out / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")

    # 1. power first
    res["power"] = power_t1(pm, cfg, order)
    save()
    log_stage(log_dir, "reaction_eval", "power", power=res["power"])

    # 2. gates
    res["g1"] = g1_test(rows, reps, seed)
    res["g0"] = g0_test(rows, cfg)
    save()
    log_stage(log_dir, "reaction_eval", "gates", g1=res["g1"]["passes"], g0=res["g0"]["passes"])

    # 3. T1 real and placebo, T2
    hv = int(cfg.engage.pcoe.halvings)
    res["t1"] = {v: t1(pm, cfg, order, v, reps, hv) for v in VARIANTS}
    res["t1_placebo"] = {v: t1(pre, cfg, order, v, reps, hv) for v in VARIANTS}
    ioe = pl.read_parquet(cfg.paths.outputs_root / "phase7f" / "player_matches.parquet")
    pcoe = pl.read_parquet(cfg.paths.outputs_root / "phase7e" / "player_matches.parquet")
    for name, d in (("t2", ioe), ("t2_pcoe", pcoe)):
        res[name] = t2_test(
            rows,
            d.with_columns(pl.col("a").alias("value"), pl.col("position_group").cast(pl.String)),
            cfg,
        )
    res["t2"]["positive"] = bool(res["t2"]["r"] < 0 and res["t2"]["hi95"] < 0)
    res["verdict"] = verdict(res, cfg)
    save()
    log_stage(log_dir, "reaction_eval", "t", verdict=res["verdict"]["verdict"])

    # 4. descriptive
    res["moment"] = moment_logistic(rows, cfg)
    res["icc"] = icc_block(pm, cfg)
    res["positions"] = positions(pm)
    res["habits"] = habit_overlap(pm, cfg)
    res["overlap"] = overlap(pm, cfg)
    save()

    # 5. arms
    low, high = [float(x) for x in r.dv_arms_mps]
    res["arms"] = {
        f"rise of {low} m/s": arm(rows, "latency_low_dv_s", cfg, order),
        f"rise of {high} m/s": arm(rows, "latency_high_dv_s", cfg, order),
        f"within {r.near_arm_m:.0f} m of the path end": arm(
            rows.filter(pl.col("dist_target_m") <= float(r.near_arm_m)), "latency_s", cfg, order
        ),
        f"toward the ball's position {r.ball_arm_s:.0f} s after release": arm(
            rows, "latency_ball_s", cfg, order
        ),
    }
    pose = rows.filter(pl.col("latency_3d_s").is_not_null())
    res["within_match_3d"] = within_match_split(pose, "latency_3d_s", cfg)
    res["within_match_2d"] = within_match_split(pose, "latency_s", cfg)

    # 6. D1, post hoc
    res["d1"] = d1_block(
        rows,
        cfg,
        order,
        ioe.with_columns(pl.col("a").alias("value"), pl.col("position_group").cast(pl.String)),
    )
    save()

    res["curve"] = curve_figure(rows, cfg, FIG_CURVE)
    trait_figure(rows, cfg, order, FIG_TRAIT)
    save()
    REPORT.write_text(report(res, cfg), encoding="utf-8", newline="\n")
    log_stage(log_dir, "reaction_eval", "done", verdict=res["verdict"]["verdict"])


if __name__ == "__main__":
    app()
