"""Phase 7f: interceptions over expected (IOE) as a defender trait, as pre-registered.

    uv run python -m scripts.ioe_eval --config configs/paths.yaml

Runs `docs/phase7f_analysis_plan.md`:
- the leave-one-match-out expected model;
- the power simulation **first** (written to `outputs/phase7f/results.json` before T1);
- T1 (across-match split-half of IOE per 100 opportunities: raw, position removed, position +
  team-match removed) under the one-sided rule, with "matches needed";
- coverage, calibration, ICC, positions, overlap, team level, face validity;
- the arms, including D1 (undetected defenders).

Writes `docs/phase7f_results.md`, `docs/figures/phase7f_ioe.png` and `outputs/phase7f/`.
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.metrics import reliability as R  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow.payoff import rcs_basis, rcs_knots  # noqa: E402
from scripts.facing_eval import _json  # noqa: E402
from scripts.pcoe_eval import (  # noqa: E402
    face_validity,
    habit_overlap,
    icc_block,
    player_matches,
    positions,
    team_level,
)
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
FIG = Path("docs/figures/phase7f_ioe.png")
REPORT = Path("docs/phase7f_results.md")
VARIANTS = ("a", "b", "c")
LABELS = {"a": "raw", "b": "position removed", "c": "position + team-match removed"}


# --------------------------------------------------------------------------- rows and expected


def select(opp: pl.DataFrame, margin: str = "margin_s", shift: float = 0.0, window: float = 1.0,
           lofted: bool = False, detected_only: bool = True, max_len: float | None = None,
           recovery: bool = False) -> pl.DataFrame:  # fmt: skip
    """Opportunity rows for one specification; `m` is the margin used, `y` the outcome."""
    d = opp.with_columns((pl.col(margin) + shift).alias("m"))
    if detected_only:
        d = d.filter(pl.col("detected")).with_columns(pl.col("n_better").alias("nb"))
    else:
        d = d.with_columns(pl.col("n_better_all").alias("nb"))
    if not lofted:
        d = d.filter(~pl.col("lofted"))
    if max_len is not None:
        d = d.filter(pl.col("path_m") <= max_len)
    y = (pl.col("intercepted") | pl.col("recovered")) if recovery else pl.col("intercepted")
    return d.filter(pl.col("m") >= -window).with_columns(
        y.cast(pl.Float64).alias("y"), pl.col("position_group").cast(pl.String).fill_null("unknown")
    )


def features(train: pl.DataFrame, test: pl.DataFrame, df: int) -> tuple[np.ndarray, np.ndarray]:
    knots = rcs_knots(train["m"].to_numpy(), df)
    phases = sorted(set(train["phase_type"].cast(pl.String).to_list()))[1:]

    def build(d: pl.DataFrame) -> np.ndarray:
        cols = [rcs_basis(d["m"].to_numpy(), knots)]
        cols.append(d.select("path_m", "ball_speed", "along", "nb").to_numpy().astype(np.float64))
        ph = d["phase_type"].cast(pl.String).to_numpy()
        cols.append(
            np.column_stack([(ph == p).astype(float) for p in phases])
            if phases
            else np.zeros((d.height, 0))
        )
        return np.column_stack(cols)

    return build(train), build(test)


def expected(rows: pl.DataFrame, cfg: Config, model: str = "logistic") -> np.ndarray:
    """Leave-one-match-out expected interception probability per row."""
    df = int(cfg.engage.intercept.spline_df)
    out = np.full(rows.height, np.nan)
    mids = rows["match_id"].to_numpy()
    y = rows["y"].to_numpy()
    for mid in np.unique(mids):
        te, tr = mids == mid, mids != mid
        Xtr, Xte = features(rows.filter(pl.Series(tr)), rows.filter(pl.Series(te)), df)
        if model == "logistic":
            sc = StandardScaler().fit(Xtr)
            m = LogisticRegression(C=1e4, max_iter=5000).fit(sc.transform(Xtr), y[tr])
            out[te] = m.predict_proba(sc.transform(Xte))[:, 1]
        else:
            m = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05,
                                               random_state=int(cfg.engage.seed)).fit(Xtr, y[tr])  # fmt: skip
            out[te] = m.predict_proba(Xte)[:, 1]
    return out


# --------------------------------------------------------------------------- T1 (one-sided)


def t1(pm: pl.DataFrame, cfg: Config, order: dict, variant: str, reps: int, halvings: int) -> dict:
    ic = cfg.engage.intercept
    units = pm.select(
        "player_id",
        pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("order"),
        pl.col(variant).cast(pl.Float64).alias("value"),
        pl.col("n").cast(pl.Float64).alias("weight"),
    )
    h = R.halves(units, "odd_even", float(ic.min_half_opportunities), 2)
    res = R.split_half(h["a"].to_numpy(), h["b"].to_numpy())
    rng = np.random.default_rng(int(cfg.engage.seed))
    a, b = h["a"].to_numpy(), h["b"].to_numpy()
    vals = []
    for _ in range(int(reps)):
        i = rng.integers(0, a.size, a.size)
        if a.size > 2 and np.std(a[i]) > 0 and np.std(b[i]) > 0:
            vals.append(R.r_full_of(a[i], b[i]))
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    q = float(ic.one_sided_q)
    p = np.percentile(vals, [100 * q, 2.5, 97.5, 100 * (1 - q)]) if vals.size else [np.nan] * 4
    rand = []
    for _ in range(int(halvings)):
        hr = R.halves(units, "random", float(ic.min_half_opportunities), 2, rng)
        if hr.height >= 3:
            rand.append(R.split_half(hr["a"].to_numpy(), hr["b"].to_numpy())["r_full"])
    matches = (
        pm.filter(pl.col("player_id").is_in(h["player_id"].implode())).group_by("player_id").len()
    )
    m_med = float(matches["len"].median()) if matches.height else float("nan")

    def need(r: float, target: float) -> float:
        return (
            float("inf")
            if not np.isfinite(r) or r <= 0
            else float(R.lengthening_for(r, target) * m_med)
        )

    r = res["r_full"]
    return {
        **res, "p_lo_one_sided": float(p[0]), "lo95": float(p[1]), "hi95": float(p[2]),
        "p_hi_one_sided": float(p[3]), "passes": bool(np.isfinite(p[0]) and p[0] > 0),
        "random_mean": float(np.mean(rand)) if rand else float("nan"),
        "matches_per_player_median": m_med,
        "matches_needed_0_5": need(r, 0.5), "matches_needed_0_8": need(r, 0.8),
        "matches_needed_0_8_at_p_hi": need(float(p[3]), 0.8),
        "matches_needed_0_8_at_p_lo": need(float(p[0]), 0.8),
    }  # fmt: skip


def pm_of(rows: pl.DataFrame, e: np.ndarray, min_opps: int) -> pl.DataFrame:
    return player_matches(rows, 100.0 * (rows["y"].to_numpy() - e), min_opps)


def spec_t1(
    rows: pl.DataFrame, cfg: Config, order: dict, min_opps: int, reps: int, model: str = "logistic"
) -> dict:
    e = expected(rows, cfg, model)
    pm = pm_of(rows, e, min_opps)
    out = {v: t1(pm, cfg, order, v, reps, 0) for v in ("b", "c")}
    out["n_rows"], out["player_matches"] = rows.height, pm.height
    out["interceptions"], out["expected"] = int(rows["y"].sum()), float(e.sum())
    return out


# --------------------------------------------------------------------------- power


def power(rows: pl.DataFrame, e: np.ndarray, cfg: Config, order: dict) -> dict:
    ic = cfg.engage.intercept
    rng = np.random.default_rng(int(cfg.engage.seed) + 3)
    players = rows["player_id"].to_numpy()
    uniq, codes = np.unique(players, return_inverse=True)
    logit = np.log(np.clip(e, 1e-6, 1 - 1e-6) / np.clip(1 - e, 1e-6, 1))
    out = {"sigmas": [float(s) for s in ic.power_sigmas], "power": {}, "median_r_full": {}}
    for s in ic.power_sigmas:
        hits, rs = 0, []
        for _ in range(int(ic.power_reps)):
            u = rng.normal(0.0, float(s), uniq.size)[codes]
            ys = rng.random(rows.height) < 1.0 / (1.0 + np.exp(-(logit + u)))
            sim = rows.with_columns(pl.Series("y", ys.astype(np.float64)))
            pm = pm_of(sim, e, int(ic.min_opportunities))
            res = t1(pm, cfg, order, "b", int(ic.power_bootstrap_reps), 0)
            hits += res["passes"]
            rs.append(res["r_full"])
        out["power"][float(s)] = hits / int(ic.power_reps)
        out["median_r_full"][float(s)] = float(np.nanmedian(rs))
    out["false_positive_rate"] = out["power"].get(0.0)
    out["reps"], out["bootstrap_reps"] = int(ic.power_reps), int(ic.power_bootstrap_reps)
    return out


# --------------------------------------------------------------------------- report


def calibration(rows: pl.DataFrame, e: np.ndarray) -> pl.DataFrame:
    d = rows.select("m", "y").with_columns(pl.Series("e", e))
    return (
        d.with_columns(
            (pl.col("m").rank("ordinal") * 10 / (pl.len() + 1))
            .floor()
            .cast(pl.Int8)
            .alias("decile")
        )
        .group_by("decile")
        .agg(
            pl.len().alias("rows"),
            pl.col("m").mean().alias("margin_mean_s"),
            pl.col("y").sum().alias("actual"),
            pl.col("e").sum().alias("expected"),
        )  # fmt: skip
        .sort("decile")
        .with_columns(pl.col("decile") + 1)
    )


def figure(cal: pl.DataFrame, pm: pl.DataFrame, cfg: Config, order: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    x = cal["margin_mean_s"].to_numpy()
    ax.plot(
        x,
        cal["expected"].to_numpy(),
        "-",
        color=MUTED,
        linewidth=1.6,
        label="expected (out of match)",
    )
    ax.plot(
        x,
        cal["actual"].to_numpy(),
        "o",
        color=LEAGUE_C,
        markersize=6,
        markeredgecolor=SURFACE,
        label="actual",
    )
    ax.set_xlabel(
        "time margin to the pass path, decile mean (s; > 0 = could get there first)",
        fontsize=8,
        color=INK_2,
    )
    ax.set_ylabel("interceptions", fontsize=8, color=INK_2)
    ax.set_title("Expected vs actual interceptions", loc="left", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    style(ax, "y")
    ax = axes[1]
    units = pm.select("player_id", pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("order"),
                      pl.col("b").alias("value"), pl.col("n").cast(pl.Float64).alias("weight"))  # fmt: skip
    h = R.halves(units, "odd_even", float(cfg.engage.intercept.min_half_opportunities), 2)
    ax.scatter(h["a"], h["b"], s=22, color=LEAGUE_C, edgecolor=SURFACE, linewidth=0.8)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel(
        "IOE per 100 opportunities, odd matches (position removed)", fontsize=8, color=INK_2
    )
    ax.set_ylabel("even matches", fontsize=8, color=INK_2)
    ax.set_title("Same defender, different matches", loc="left", fontsize=9, color=INK)
    style(ax, "both")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def player_mean(d: pl.DataFrame, col: str) -> pl.DataFrame:
    return d.group_by("player_id").agg(
        ((pl.col(col) * pl.col("n")).sum() / pl.col("n").sum()).alias(col)
    )


def fmt_need(x: float) -> str:
    return "never (r <= 0)" if not np.isfinite(x) else f"{x:.0f}"


def verdict(res: dict, cfg: Config) -> dict:
    ic = cfg.engage.intercept
    b, c = res["t1"]["b"]["passes"], res["t1"]["c"]["passes"]
    pw = res["power"]["power"].get(float(ic.power_gate_sigma), float("nan"))
    under = not (pw >= float(ic.power_gate))
    if b and c:
        v, line = "individual performance candidate", "propose IOE to the user (ask first)"
    elif b:
        v, line = "team-or-player", "stable, but not separable from the team's game"
    else:
        v = "underpowered" if under else "not stable"
        line = ("the design could not have seen a real skill" if under else
                "interceptions over expected are not a measurable individual skill at this data scale")  # fmt: skip
    return {
        "b_passes": b,
        "c_passes": c,
        "gate_power": pw,
        "underpowered": under,
        "verdict": v,
        "action": line,
    }


def report(res: dict, cal: pl.DataFrame, fv: pl.DataFrame, cfg: Config) -> str:
    v, pw, t, fu, cov = res["verdict"], res["power"], res["t1"], res["funnel"], res["coverage"]
    t_rows = [
        f"| {LABELS[k]} | {t[k]['n']} | {t[k]['r_half']:+.3f} | **{t[k]['r_full']:+.3f}** | "
        f"{t[k]['p_lo_one_sided']:+.3f} | [{t[k]['lo95']:+.3f}, {t[k]['hi95']:+.3f}] | "
        f"{fmt_need(t[k]['matches_needed_0_5'])} | {fmt_need(t[k]['matches_needed_0_8'])} | "
        f"{'pass' if t[k]['passes'] else 'fail'} |"
        for k in VARIANTS
    ]
    arm_rows = [
        f"| {name} | {a['n_rows']:,} | {a['interceptions']:,} | {a['b']['r_full']:+.3f} (5th pct {a['b']['p_lo_one_sided']:+.3f}) "
        f"{'pass' if a['b']['passes'] else 'fail'} | {a['c']['r_full']:+.3f} (5th pct {a['c']['p_lo_one_sided']:+.3f}) "
        f"{'pass' if a['c']['passes'] else 'fail'} |"
        for name, a in res["arms"].items()
    ]
    p_rows = [
        f"| {s:g} | {pw['power'][s]:.3f} | {pw['median_r_full'][s]:+.3f} |" for s in pw["sigmas"]
    ]
    ic, pos, ov, tl = res["icc"]["point"], res["positions"], res["habits"], res["team_level"]
    reach = res["reach"]
    lines = [
        "# Phase 7f results — interceptions over expected (IOE)",
        "",
        "Generated by `scripts/ioe_eval.py` from the pre-registered plan (`docs/phase7f_analysis_plan.md`, "
        "committed `275c244` before this code existed; deviation D1 and clarifications C1–C4 written before this "
        "run). IOE > 0 = more interceptions than the situation predicts (better). One-sided rule: T1 passes when "
        "the 5th percentile of the bootstrap r_full is above 0.",
        "",
        "## Verdict",
        "",
        f"- **{v['verdict']}** — {v['action']}.",
        f"- Position removed (b): {'pass' if v['b_passes'] else 'fail'}; + team-match removed (c): "
        f"{'pass' if v['c_passes'] else 'fail'}. Power at sigma {cfg.engage.intercept.power_gate_sigma:g}: "
        f"{v['gate_power']:.2f} (gate {cfg.engage.intercept.power_gate:g}).",
        "",
        "## Data",
        "",
        f"- 3D reach (pose matches): **{reach['population_reach_m']:.2f} m** ({reach['players']} players, p10–p90 "
        f"{reach['p10_m']:.2f}–{reach['p90_m']:.2f} m; Spearman with estimated height {reach['spearman_height']:.2f}).",
        f"- Passes kept {fu['passes_kept']:,} of {fu['pass_events']:,} pass events (restarts {fu['pass_events'] - fu.get('not_restart', 0):,}"
        f" incl. earlier filters; slow {fu.get('drop_slow', 0):,}, length {fu.get('drop_length', 0):,}).",
        f"- Primary opportunity rows (detected, ground passes, margin >= -1 s): {res['primary_rows']:,}; "
        f"{res['primary_interceptions']:,} interceptions, {res['primary_expected']:.0f} expected; "
        f"{res['pm_stats']['qualifying']:,} qualifying player-matches (>= {cfg.engage.intercept.min_opportunities} "
        f"opportunities; median {res['pm_stats']['median_opps']:.0f}), {res['pm_stats']['multi']} players with >= 2.",
        f"- **Coverage:** of {cov['outfield_interceptions']:,} outfield interceptions after kept passes, "
        f"{cov['primary']:.1%} are in the primary opportunity set, {cov['d1']:.1%} with undetected defenders (D1).",
        "",
        "## Power first (§3)",
        "",
        f"Planted per-player skill on the log-odds, {pw['reps']} replicates per sigma, {pw['bootstrap_reps']} "
        f"bootstrap draws. False-positive rate at 0: {pw['false_positive_rate']:.3f} (expected about 0.05).",
        "",
        "| sigma (log-odds SD between players) | power | median r_full |",
        "|---|---|---|",
        *p_rows,
        "",
        "## T1 — is IOE a trait?",
        "",
        "| variant | players | r_half | r_full | 5th pct (one-sided) | 95 % CI | matches for 0.5 | matches for 0.8 | rule |",
        "|---|---|---|---|---|---|---|---|---|",
        *t_rows,
        "",
        f"Median matches per player in T1: {t['b']['matches_per_player_median']:.0f}. Random halvings (b): "
        f"{t['b']['random_mean']:+.3f}.",
        "",
        "![ioe](figures/phase7f_ioe.png)",
        "",
        "## Arms (none decides)",
        "",
        "| arm | rows | interceptions | r_full (b) | r_full (c) |",
        "|---|---|---|---|---|",
        *arm_rows,
        "",
        "## Descriptive",
        "",
        f"- **ICC** (raw IOE, players within teams): player {ic.get('icc_player', float('nan')):.3f}, team "
        f"{ic.get('icc_team', float('nan')):.3f}.",
        f"- **Position groups:** epsilon² {pos['eps2']:.3f} (p {pos['p']:.3g}). Weighted means per 100: "
        + ", ".join(f"{g} {m:+.2f}" for g, m in sorted(pos["weighted_mean_by_group"].items()))
        + ".",
        "- **Overlap** (players, position removed, Spearman): "
        + ", ".join(f"{k} {d['rho']:+.3f}" for k, d in ov.items())
        + f"; with PCOE (7e) {res['pcoe_overlap']['rho']:+.3f} "
        f"({res['pcoe_overlap']['n']} players).",
        f"- **Team level:** team IOE per 100 vs shots conceded per 90 {tl['shots_per90']['rho']:+.3f} "
        f"[{tl['shots_per90']['lo']:+.3f}, {tl['shots_per90']['hi']:+.3f}] (n {tl['shots_per90']['n']}).",
        "",
        "Calibration (primary rows, out of match):",
        "",
        md(cal, 2),
        "",
        f"### Face validity: the {cfg.engage.pcoe.top_n} highest and lowest on (c)",
        "",
        "A check on spread, not a ranking (CIs over each player's matches). Here `pcoe_c` is IOE per 100 (c).",
        "",
        md(fv, 2),
        "",
    ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    ic = cfg.engage.intercept
    out_dir = cfg.paths.outputs_root / "phase7f"
    log_dir = cfg.paths.outputs_root / "logs"
    order = match_order(cfg)
    opp = scan(cfg.paths.derived_root, "pass_opportunities").collect()
    funnel: dict = {}
    for f in sorted((out_dir / "funnel").glob("match_id=*.json")):
        for k, val in json.loads(f.read_text(encoding="utf-8")).items():
            if k != "match_id":
                funnel[k] = funnel.get(k, 0) + int(val)
    res: dict = {"funnel": funnel, "reach": {k: v for k, v in json.loads((out_dir / "reach.json").read_text()).items() if k != "per_player"}}  # fmt: skip

    rows = select(opp, window=float(ic.relevant_margin_s))
    e = expected(rows, cfg)
    pm = pm_of(rows, e, int(ic.min_opportunities))
    pm.write_parquet(out_dir / "player_matches.parquet")
    res["primary_rows"], res["primary_interceptions"], res["primary_expected"] = rows.height, int(rows["y"].sum()), float(e.sum())  # fmt: skip
    res["pm_stats"] = {"qualifying": pm.height, "median_opps": float(pm["n"].median()),
                       "multi": int((pm.group_by("player_id").len()["len"] >= 2).sum())}  # fmt: skip

    # 1. power first: written before T1
    res["power"] = power(rows, e, cfg, order)
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(log_dir, "ioe_eval", "power", power=res["power"]["power"])

    # 2. T1
    reps = int(cfg.engage.bootstrap_reps)
    res["t1"] = {v: t1(pm, cfg, order, v, reps, int(cfg.engage.pcoe.halvings)) for v in VARIANTS}
    res["verdict"] = verdict(res, cfg)
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(log_dir, "ioe_eval", "t1", verdict=res["verdict"]["verdict"])

    # 3. arms
    w = float(ic.relevant_margin_s)
    mo = int(ic.min_opportunities)
    arms: dict = {}
    arms["reach 0 m"] = spec_t1(select(opp, "margin_r0_s", window=w), cfg, order, mo, reps)
    arms["reach 0.5 m"] = spec_t1(select(opp, "margin_r05_s", window=w), cfg, order, mo, reps)
    for r_s in ic.reaction_arms_s:
        shift = float(cfg.passblock.reaction_s) - float(r_s)
        arms[f"reaction {r_s:g} s"] = spec_t1(
            select(opp, shift=shift, window=w), cfg, order, mo, reps
        )
    for win in ic.window_arms_s:
        arms[f"window margin >= -{win:g} s"] = spec_t1(
            select(opp, window=float(win)), cfg, order, mo, reps
        )
    for m_arm in ic.min_opportunity_arms:
        arms[f"min_opportunities {m_arm}"] = spec_t1(rows, cfg, order, int(m_arm), reps)
    arms["lofted passes included"] = spec_t1(
        select(opp, window=w, lofted=True), cfg, order, mo, reps
    )
    arms["recovery within 2 s counted"] = spec_t1(
        select(opp, window=w, recovery=True), cfg, order, mo, reps
    )
    arms["gradient-boosted expected model"] = spec_t1(rows, cfg, order, mo, reps, "gbm")
    arms[f"passes <= {ic.short_pass_m:g} m"] = spec_t1(select(opp, window=w, max_len=float(ic.short_pass_m)), cfg, order, mo, reps)  # fmt: skip
    arms["D1: undetected defenders included (post hoc)"] = spec_t1(select(opp, window=w, detected_only=False), cfg, order, mo, reps)  # fmt: skip
    res["arms"] = arms

    # 4. descriptive
    d1_rows = select(opp, window=w, detected_only=False)
    n_out = int(funnel.get("interceptions_by_outfield", 0))
    res["coverage"] = {"outfield_interceptions": n_out,
                       "primary": rows["y"].sum() / n_out if n_out else float("nan"),
                       "d1": d1_rows["y"].sum() / n_out if n_out else float("nan")}  # fmt: skip
    res["icc"] = icc_block(pm, cfg)
    res["positions"] = positions(pm)
    res["habits"] = habit_overlap(pm, cfg)
    pc = pl.read_parquet(cfg.paths.outputs_root / "phase7e" / "player_matches.parquet")
    j = player_mean(pm, "b").join(player_mean(pc, "b").rename({"b": "pcoe_b"}), on="player_id")

    res["pcoe_overlap"] = {"rho": float(spearmanr(j["b"], j["pcoe_b"]).statistic), "n": j.height}
    res["team_level"] = team_level(rows, 100.0 * (rows["y"].to_numpy() - e), cfg)
    fv = face_validity(pm, cfg)
    cal = calibration(rows, e)
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    figure(cal, pm, cfg, order, FIG)
    REPORT.write_text(report(res, cal, fv, cfg), encoding="utf-8", newline="\n")
    log_stage(log_dir, "ioe_eval", "done", verdict=res["verdict"]["verdict"])


if __name__ == "__main__":
    app()
