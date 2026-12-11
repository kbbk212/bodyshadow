"""Phase 7d: the presser's body (Q1-Q4) and press quality vs performance (P1-P3), as pre-registered.

    uv run python -m scripts.press_eval --config configs/paths.yaml

Runs `docs/phase7d_analysis_plan.md`:
- Q1 measured/dot ratio of lanes closed by the presser (pose matches, possession bootstrap);
- Q2 the carrier's pass choice with three lane states (conditional logit, possession bootstrap
  stratified by match);
- Q3 forward-lane closure rates, angle and outcome rates; Q4 the 2D bridge (LOMO AUC);
- P1 forward lane closed by the presser vs the carrier's progress (7c regression);
- P2 the per-player closing rate as a trait (7e split-half);
- P3 that rate from other matches vs the progress conceded over expected (7e PCOE).
Writes `docs/phase7d_results.md`, `docs/figures/phase7d_press.png` and `outputs/phase7d/`.

Needs `build_press_shadow`, `build_engagements`, and the 7c habit cache for nothing (P3 uses PCOE).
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.geometry.frames import GoalFrame  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.metrics.scoring import cluster_bootstrap_ratio  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow import choice, payoff, press  # noqa: E402
from bodyshadow.value.shot_value import location_base  # noqa: E402
from scripts.facing_eval import _json, fmt_ci, primary_units  # noqa: E402
from scripts.pcoe_eval import player_matches, trait  # noqa: E402
from scripts.validate import (  # noqa: E402
    INK,
    INK_2,
    LEAGUE_C,
    POSE_C,
    SURFACE,
    match_order,
    style,
)

app = typer.Typer(add_completion=False)
FIG = Path("docs/figures/phase7d_press.png")
REPORT = Path("docs/phase7d_results.md")
KEYS = ["match_id", "event_id"]
CHOICE_COV = ["log_lane_m", "forward_m", "receiver_pressure_m", "receiver_detected_f"]


def cluster_col() -> pl.Expr:
    return (pl.col("match_id").cast(pl.Int64) * 1_000_000 + pl.col("possession_id").cast(pl.Int64)).alias("cluster")  # fmt: skip


def band_expr(edges) -> pl.Expr:
    e = [float(x) for x in edges]
    labels = [f"{a:g}-{b:g} m" for a, b in zip(e[:-1], e[1:], strict=False)] + [f"{e[-1]:g}+ m"]
    expr = pl.lit(labels[-1])
    for i in range(len(e) - 1, 0, -1):
        expr = pl.when(pl.col("presser_dist_m") < e[i]).then(pl.lit(labels[i - 1])).otherwise(expr)
    return expr.alias("band")


# --------------------------------------------------------------------------- Q1


def q1(lanes: pl.DataFrame, shadow: pl.DataFrame, cfg: Config) -> dict:
    r_ball, dot = float(cfg.shadow.ball_radius_m), float(cfg.shadow.dot_width_m)
    reps, seed = int(cfg.engage.bootstrap_reps), int(cfg.engage.seed)
    rows = (
        shadow.filter(pl.col("is_presser") & pl.col("width_measured_m").is_not_null())
        .join(
            lanes.select(*KEYS, "receiver_id", "subtype", "presser_dist_m", "possession_id"),
            on=[*KEYS, "receiver_id"],
        )  # fmt: skip
        .with_columns(
            (pl.col("perp_dist_m") < pl.col("width_measured_m") / 2 + r_ball).alias("meas"),
            (pl.col("perp_dist_m") < dot / 2 + r_ball).alias("dot"),
            (pl.col("perp_dist_m") < pl.col("width_canonical_m") / 2 + r_ball).alias("canon"),
            cluster_col(),
            band_expr(cfg.engage.press.distance_bands_m),
        )
    )

    def ratio(df, num, den) -> dict:
        p, lo, hi = cluster_bootstrap_ratio(df, num, den, "cluster", "match_id", reps, seed)
        return {
            "ratio": p,
            "lo": lo,
            "hi": hi,
            "num": int(df[num].sum()),
            "den": int(df[den].sum()),
        }

    canon_rows = rows.filter(pl.col("canon").is_not_null())
    out = {
        "rows": rows.height,
        "instants": rows.select(KEYS).unique().height,
        "measured_over_dot": ratio(rows, "meas", "dot"),
        "measured_over_canonical": ratio(canon_rows, "meas", "canon"),
        "canonical_over_dot": ratio(canon_rows, "canon", "dot"),
        "by_subtype": {s: ratio(g, "meas", "dot") for (s,), g in rows.group_by(pl.col("subtype").cast(pl.String))},
        "by_band": {b: ratio(g, "meas", "dot") for (b,), g in rows.group_by("band")},
        "median_width_m": float(rows["width_measured_m"].median()),
    }  # fmt: skip
    lo = out["measured_over_dot"]["lo"]
    out["positive"] = bool(np.isfinite(lo) and lo > 1)
    out["posture_more_than_7b"] = bool(out["measured_over_canonical"]["lo"] > 1.38)
    return out


# --------------------------------------------------------------------------- Q2


def choice_sets(
    flags: pl.DataFrame, shadow: pl.DataFrame, width: str | None
) -> tuple[pl.DataFrame, dict]:
    """Pass sets with one chosen lane; with a width column, sets with any unjudged defender drop."""
    rows = flags.filter(pl.col("ends_in_pass") & pl.col("chosen").is_not_null())
    counts = {"sets": rows.select(KEYS).unique().height}
    if width is not None:
        bad = shadow.filter(pl.col(width).is_null()).select(KEYS).unique()
        rows = rows.join(bad, on=KEYS, how="anti")
        counts["sets_all_bodies_judged"] = rows.select(KEYS).unique().height
    rows = rows.drop_nulls(["closed_by_presser", "receiver_pressure_m"]).with_columns(
        pl.col("lane_m").log().alias("log_lane_m"),
        pl.col("receiver_detected").cast(pl.Float64).alias("receiver_detected_f"),
        cluster_col(),
    )
    n = pl.col("chosen").cast(pl.Int32).sum().over(KEYS)
    rows = rows.filter(n == 1)
    counts["sets_kept"] = rows.select(KEYS).unique().height
    return rows.sort(*KEYS, "receiver_id"), counts


def _codes(df: pl.DataFrame, cols) -> np.ndarray:
    return df.select(pl.struct(cols).rank("dense").cast(pl.Int64)).to_series().to_numpy() - 1


def clogit_boot(rows: pl.DataFrame, names: list[str], reps: int, seed: int) -> dict:
    X = rows.select([pl.col(c).cast(pl.Float64) for c in names]).to_numpy()
    y = rows["chosen"].cast(pl.Float64).to_numpy()
    g = _codes(rows, KEYS)
    fit = choice.clogit(X, y, g)
    cl = _codes(rows, ["cluster"])
    cl_ids = np.unique(cl)
    cl_match = rows.select("cluster", "match_id").unique().sort("cluster")["match_id"].to_numpy()
    members = [np.flatnonzero(cl == c) for c in cl_ids]
    blocks = [np.flatnonzero(cl_match == m) for m in np.unique(cl_match)]
    rng = np.random.default_rng(seed)
    n_groups = int(g.max()) + 1
    draws, fails = [], 0
    for _ in range(int(reps)):
        pick = np.concatenate([rng.choice(b, b.size, replace=True) for b in blocks])
        idx = [members[c] for c in pick]
        Xb = np.concatenate([X[i] for i in idx])
        yb = np.concatenate([y[i] for i in idx])
        gb = np.concatenate([g[i] + j * n_groups for j, i in enumerate(idx)])
        res = choice.clogit(Xb, yb, gb)
        if res["converged"]:
            draws.append(res["beta"])
        else:
            fails += 1
    arr = np.asarray(draws)
    out = {"n_sets": int(np.unique(g).size), "n_rows": rows.height, "failures": fails, "reps": reps,
           "converged": bool(fit["converged"])}  # fmt: skip
    for i, n in enumerate(names):
        lo, hi = np.percentile(arr[:, i], [2.5, 97.5])
        out[n] = {"beta": float(fit["beta"][i]), "lo": float(lo), "hi": float(hi)}
    if "closed_by_other" in names:
        d = arr[:, 0] - arr[:, 1]
        lo, hi = np.percentile(d, [2.5, 97.5])
        out["presser_minus_other"] = {"beta": float(fit["beta"][0] - fit["beta"][1]), "lo": float(lo), "hi": float(hi)}  # fmt: skip
    return out


def q2(
    flags_meas: pl.DataFrame, flags_dot: pl.DataFrame, shadow: pl.DataFrame, cfg: Config
) -> dict:
    reps, seed = int(cfg.engage.bootstrap_reps), int(cfg.engage.seed)
    rows, counts = choice_sets(flags_meas, shadow, "width_measured_m")
    names = ["closed_by_presser", "closed_by_other", *CHOICE_COV]
    fallback = counts["sets_kept"] < int(cfg.engage.press.min_choice_sets)
    if fallback:
        names = ["closed_by_presser", *CHOICE_COV]
    res = clogit_boot(rows, names, reps, seed)
    league_rows, league_counts = choice_sets(flags_dot, shadow, None)
    league = clogit_boot(
        league_rows, ["closed_by_presser", "closed_by_other", *CHOICE_COV], reps, seed
    )
    p = res["closed_by_presser"]
    positive = p["beta"] < 0 and p["hi"] < 0
    steer_more = "presser_minus_other" in res and res["presser_minus_other"]["hi"] < 0
    return {"pose": res, "pose_counts": counts, "fallback": fallback, "positive": bool(positive),
            "presser_steers_more": bool(steer_more), "league_dot": league,
            "league_counts": league_counts}  # fmt: skip


# --------------------------------------------------------------------------- Q3, Q4


def rate_ci(df: pl.DataFrame, col: str, reps: int, seed: int) -> dict:
    d = df.drop_nulls(col)
    codes, strata = payoff.cluster_codes(d)
    W = payoff.cluster_weights(strata, reps, seed)
    s = np.bincount(codes, weights=d[col].cast(pl.Float64).to_numpy(), minlength=strata.size)
    c = np.bincount(codes, minlength=strata.size).astype(float)
    boot = (W @ s) / (W @ c)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "rate": float(d[col].cast(pl.Float64).mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n": d.height,
    }


def q3(inst_dot: pl.DataFrame, inst_meas: pl.DataFrame, eng: pl.DataFrame, cfg: Config) -> dict:
    reps, seed = 1000, int(cfg.engage.seed)
    fwd = inst_dot.filter(pl.col("has_forward_lane"))
    by_sub = {s: rate_ci(g, "fwd_closed_presser", reps, seed) for (s,), g in fwd.group_by(pl.col("subtype").cast(pl.String))}  # fmt: skip
    fm = inst_meas.filter(pl.col("has_forward_lane") & pl.col("fwd_presser_judged"))
    meas = {s: rate_ci(g, "fwd_closed_presser", reps, seed) for (s,), g in fm.group_by(pl.col("subtype").cast(pl.String))}  # fmt: skip
    ang = eng.drop_nulls(["facing_measured_cos", "angle_of_engagement"])
    rho = float(spearmanr(ang["facing_measured_cos"], np.cos(np.radians(ang["angle_of_engagement"].to_numpy()))).statistic) if ang.height > 3 else float("nan")  # fmt: skip
    t = fwd.join(eng.select(*KEYS, "force_backward", "lost_3s"), on=KEYS, how="inner")
    outcomes = {}
    for flag in (True, False):
        g = t.filter(pl.col("fwd_closed_presser") == flag)
        outcomes["closed" if flag else "open"] = {
            "force_backward": rate_ci(g, "force_backward", reps, seed),
            "lost_3s": rate_ci(g, "lost_3s", reps, seed),
        }
    return {"dot_by_subtype": by_sub, "measured_by_subtype": meas,
            "dot_overall": rate_ci(fwd, "fwd_closed_presser", reps, seed),
            "measured_overall": rate_ci(fm, "fwd_closed_presser", reps, seed) if fm.height else None,
            "angle_spearman": rho, "angle_n": ang.height, "outcomes_by_fwd_closed": outcomes}  # fmt: skip


def q4(lanes: pl.DataFrame, shadow: pl.DataFrame, eng: pl.DataFrame, cfg: Config) -> dict:
    r_ball, dot = float(cfg.shadow.ball_radius_m), float(cfg.shadow.dot_width_m)
    fl = lanes.filter(pl.col("is_forward_lane"))
    d = (
        shadow.filter(pl.col("is_presser") & pl.col("width_measured_m").is_not_null())
        .join(fl.select(*KEYS, "receiver_id", "presser_dist_m"), on=[*KEYS, "receiver_id"])
        .join(eng.select(*KEYS, "facing_cos", "closing_speed"), on=KEYS, how="inner")
        .drop_nulls(["facing_cos", "closing_speed"])
        .with_columns(
            (pl.col("perp_dist_m") < pl.col("width_measured_m") / 2 + r_ball).cast(pl.Int8).alias("y"),
            (pl.col("perp_dist_m") < dot / 2 + r_ball).cast(pl.Float64).alias("dot_closed"),
        )
    )  # fmt: skip
    feats = ["perp_dist_m", "along", "presser_dist_m", "facing_cos", "closing_speed"]
    pooled_y, pooled_p, pooled_dot, pooled_perp, folds = [], [], [], [], {}
    for mid in sorted(d["match_id"].unique().to_list()):
        tr, te = d.filter(pl.col("match_id") != mid), d.filter(pl.col("match_id") == mid)
        if tr["y"].n_unique() < 2 or te["y"].n_unique() < 2:
            continue
        m = LogisticRegression(max_iter=1000).fit(tr.select(feats).to_numpy(), tr["y"].to_numpy())
        p = m.predict_proba(te.select(feats).to_numpy())[:, 1]
        folds[str(mid)] = float(roc_auc_score(te["y"], p))
        pooled_y.append(te["y"].to_numpy())
        pooled_p.append(p)
        pooled_dot.append(te["dot_closed"].to_numpy())
        pooled_perp.append(-te["perp_dist_m"].to_numpy())
    if not pooled_y:
        return {"rows": d.height, "auc": None}
    y = np.concatenate(pooled_y)
    return {
        "rows": d.height,
        "closed_share": float(y.mean()),
        "auc_model": float(roc_auc_score(y, np.concatenate(pooled_p))),
        "auc_dot_closed": float(roc_auc_score(y, np.concatenate(pooled_dot))),
        "auc_perp_only": float(roc_auc_score(y, np.concatenate(pooled_perp))),
        "auc_by_heldout_match": folds,
        "fwd_instants_presser_not_on_lane": int(
            fl.join(d.select(KEYS).unique(), on=KEYS, how="anti").height
        ),
    }


# --------------------------------------------------------------------------- P1-P3


def location_forward(lanes: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Arm: the forward lane = the teammate ahead with the highest Phase 5 location value."""
    meta = scan(cfg.paths.parquet_root, "match_meta").select("match_id", "pitch_length_m").collect()
    goals = {int(m): GoalFrame.canonical(cfg, float(L)) for m, L in meta.iter_rows()}
    vals = [
        location_base(np.array([x, y, 0.0]), goals[int(m)], cfg.value)
        for m, x, y in lanes.select("match_id", "receiver_x_m", "receiver_y_m").iter_rows()
    ]
    ahead = pl.col("forward_m") > 0
    out = lanes.with_columns(pl.Series("loc_value", vals, dtype=pl.Float64)).with_columns(
        pl.when(ahead).then(pl.col("loc_value")).otherwise(-1.0).alias("_v")
    )
    best = (
        out.sort(["_v", "forward_m"], descending=True).group_by(KEYS, maintain_order=True).first()
    )
    best = best.filter(pl.col("_v") >= 0).select(*KEYS, "receiver_id", pl.lit(True).alias("_best"))
    return (
        out.join(best, on=[*KEYS, "receiver_id"], how="left")
        .with_columns(pl.col("_best").fill_null(False).alias("is_forward_lane"))
        .drop("_v", "_best", "loc_value")
    )


def p_rows(rows7c: pl.DataFrame, inst: pl.DataFrame) -> pl.DataFrame:
    return rows7c.join(
        inst.filter(pl.col("has_forward_lane")).select(
            *KEYS,
            pl.col("fwd_closed_presser").cast(pl.Float64),
            pl.col("fwd_closed_other").cast(pl.Float64),
        ),
        on=KEYS,
        how="inner",
    ).drop_nulls(["fwd_closed_presser", "fwd_closed_other"])


def p1_fit(rows: pl.DataFrame, cfg: Config, outcome: str = "progress_m") -> dict:
    e = cfg.engage
    d = payoff.design(rows, cfg, ("fwd_closed_presser", "fwd_closed_other"))
    codes, strata = payoff.cluster_codes(rows)
    W = payoff.cluster_weights(strata, int(e.bootstrap_reps), int(e.seed))
    y = rows[outcome].cast(pl.Float64).to_numpy()
    bp = payoff.ClusterBoot(d.X, codes, W, d.col("fwd_closed_presser"))
    bo = payoff.ClusterBoot(d.X, codes, W, d.col("fwd_closed_other"))
    (pp, rp), (po, ro) = bp.coef(y), bo.coef(y)
    return {"presser": payoff.summarise(pp, rp), "other": payoff.summarise(po, ro),
            "presser_minus_other": payoff.summarise(pp - po, rp - ro), "n_units": rows.height,
            "n_clusters": int(strata.size)}  # fmt: skip


def p1(rows: pl.DataFrame, cfg: Config) -> dict:
    res = p1_fit(rows, cfg)
    signs = []
    for mid in sorted(rows["match_id"].unique().to_list()):
        sub = rows.filter(pl.col("match_id") != mid)
        d = payoff.design(sub, cfg, ("fwd_closed_presser", "fwd_closed_other"))
        signs.append(float(payoff.ols(d.X, sub["progress_m"].cast(pl.Float64).to_numpy())[d.col("fwd_closed_presser")]))  # fmt: skip
    share = float(np.mean([s < 0 for s in signs]))
    pr = res["presser"]
    res["lomo"] = {"negative": int(sum(s < 0 for s in signs)), "fits": len(signs), "share": share,
                   "min": min(signs), "max": max(signs)}  # fmt: skip
    res["positive"] = bool(
        pr["coef"] < 0 and pr["hi"] < 0 and share >= float(cfg.engage.lomo_sign_share)
    )
    return res


def p2(rows: pl.DataFrame, cfg: Config, order: dict) -> tuple[dict, pl.DataFrame]:
    pm = player_matches(rows, rows["fwd_closed_presser"].to_numpy(), int(cfg.engage.press.min_rows))
    t1 = trait(pm, cfg, order)
    return {"t1": t1, "player_matches": pm.height, "positive": bool(t1["b"]["passes"]),
            "individual": bool(t1["b"]["passes"] and t1["c"]["passes"])}, pm  # fmt: skip


def p3(rows7c: pl.DataFrame, resid: np.ndarray, pm: pl.DataFrame, cfg: Config) -> dict:
    hab = pm.select("match_id", "player_id", pl.col("n").cast(pl.Float64).alias("covered_s"),
                    pl.col("a").alias("close_rate"))  # fmt: skip
    df = payoff.h2_rows(rows7c, resid, hab, "close_rate", cfg, float(cfg.engage.press.min_rows))
    res = payoff.h2_test(df, int(cfg.engage.bootstrap_reps), int(cfg.engage.seed))
    pr = res["position_removed"]
    res["positive"] = bool(pr["r"] < 0 and pr["hi"] < 0)
    res["mdc"] = payoff.h2_mdc(res["n_players"])
    return res


# --------------------------------------------------------------------------- figure and report


def figure(res: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    q = res["q1"]["by_band"]
    bands = sorted(q, key=lambda b: float(b.split("-")[0].split("+")[0]))
    x = np.arange(len(bands))
    r = np.array([q[b]["ratio"] for b in bands])
    ax.bar(x, r, width=0.55, color=POSE_C, alpha=0.85)
    ax.vlines(
        x, [q[b]["lo"] for b in bands], [q[b]["hi"] for b in bands], color=INK_2, linewidth=1.4
    )
    ax.axhline(1.0, color=INK_2, linewidth=0.8)
    ax.set_xticks(x, bands)
    ax.set_ylabel("lanes closed: measured body / 0.30 m dot", fontsize=8, color=INK_2)
    ax.set_xlabel("presser-carrier distance", fontsize=8, color=INK_2)
    ax.set_title(
        "Q1  the presser's body vs a dot (pose matches)", loc="left", fontsize=9, color=INK
    )
    style(ax, "y")
    ax = axes[1]
    p1r = res["p1"]
    labels = ["presser closes\nforward lane", "another defender\ncloses it"]
    vals = [p1r["presser"], p1r["other"]]
    y = np.arange(2)
    ax.hlines(y, [v["lo"] for v in vals], [v["hi"] for v in vals], color=LEAGUE_C, linewidth=2.2)
    ax.plot(
        [v["coef"] for v in vals], y, "o", color=LEAGUE_C, markersize=7, markeredgecolor=SURFACE
    )
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("carrier progress in 5 s vs not closed (m, 95% CI)", fontsize=8, color=INK_2)
    ax.set_title(
        "P1  closing the forward lane at the press (20 matches)", loc="left", fontsize=9, color=INK
    )
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def q_verdict(res: dict) -> str:
    if res["q1"]["positive"] and res["q2"]["positive"]:
        return "Q1 + Q2: propose the README sentence to the user (ask first)"
    if res["q1"]["positive"]:
        return "the body closes more at the press, but no evidence it changes the pass: descriptive"
    return "at the press, a dot is as good as the body"


def p_verdict(res: dict) -> str:
    a, b, c = res["p1"]["positive"], res["p2"]["positive"], res["p3"]["positive"]
    if a and b and c:
        return "press-quality candidate metric: propose to the user (ask first)"
    if a and b:
        return "a stable, outcome-linked press habit that does not show up in conceded progress across matches"
    if a:
        return "a moment-level effect, not a player trait"
    return "closing the forward lane at the press is not tied to progress here"


def ratio_str(d: dict) -> str:
    return f"{d['ratio']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}] ({d['num']:,} / {d['den']:,})"


def beta_str(d: dict) -> str:
    return f"{d['beta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def t1_str(t: dict) -> str:
    return f"{t['r_full']:+.3f} [{t['r_full_lo']:+.3f}, {t['r_full_hi']:+.3f}] ({t['n']} players)"


def report(res: dict, funnel: dict, cfg: Config) -> str:
    q1r, q2r, q3r, q4r = res["q1"], res["q2"], res["q3"], res["q4"]
    p1r, p2r, p3r = res["p1"], res["p2"], res["p3"]
    arms = res["p1_arms"]
    pose = q2r["pose"]
    lines = [
        "# Phase 7d results — the presser's body and press quality",
        "",
        "Generated by `scripts/press_eval.py` from the pre-registered plan (`docs/phase7d_analysis_plan.md`, "
        "committed `be7372c` before this code existed). Every test is reported whatever its sign.",
        "",
        "## Verdicts",
        "",
        f"- **Body (Q):** Q1 {'positive' if q1r['positive'] else 'not positive'}, Q2 "
        f"{'positive' if q2r['positive'] else 'not positive'} -> {q_verdict(res)}.",
        f"- **Performance (P):** P1 {'positive' if p1r['positive'] else 'not positive'}, P2 "
        f"{'positive' if p2r['positive'] else 'not positive'}, P3 {'positive' if p3r['positive'] else 'not positive'} "
        f"-> {p_verdict(res)}.",
        "",
        "## Press instants",
        "",
        f"{funnel['instants']:,} kept 7c engagements (incl. subtype `other`) over 20 matches; dropped: carrier "
        f"undetected {funnel['carrier_undetected']:,}, carrier missing {funnel['carrier_missing']:,}, presser "
        f"undetected {funnel['presser_undetected']:,}, presser missing {funnel['presser_missing']:,}, no lanes "
        f"{funnel['no_lanes']:,}; kept {funnel['kept_instants']:,}, with a forward lane "
        f"{funnel['with_forward_lane']:,}. Pose matches: {funnel['presser_rows_measured']:,} presser lane rows "
        "with a measured body.",
        "",
        "## Q1 — lanes closed by the presser: measured body vs dot (pose matches)",
        "",
        f"{q1r['rows']:,} presser lane rows with a usable body, {q1r['instants']:,} instants; median measured width "
        f"{q1r['median_width_m']:.2f} m.",
        "",
        "| ratio | value [95 % CI] (closed / closed) |",
        "|---|---|",
        f"| measured / 0.30 m dot | **{ratio_str(q1r['measured_over_dot'])}** |",
        f"| measured / canonical | {ratio_str(q1r['measured_over_canonical'])} (7b: 1.38) |",
        f"| canonical / dot | {ratio_str(q1r['canonical_over_dot'])} |",
        *[f"| subtype {k} | {ratio_str(v)} |" for k, v in sorted(q1r["by_subtype"].items())],
        *[f"| distance {k} | {ratio_str(v)} |" for k, v in sorted(q1r["by_band"].items())],
        "",
        "![press](figures/phase7d_press.png)",
        "",
        "## Q2 — does the press body steer the pass? (conditional logit)",
        "",
        f"Pose matches, measured bodies: {q2r['pose_counts']} -> {pose['n_sets']:,} sets "
        f"({'fallback: presser flag only' if q2r['fallback'] else 'three lane states'}); bootstrap failures "
        f"{pose['failures']}/{pose['reps']}.",
        "",
        "| term | beta [95 % CI], pose (measured) | beta [95 % CI], 20 matches (dot) |",
        "|---|---|---|",
        *[
            f"| {n} | {beta_str(pose[n]) if n in pose else '-'} | {beta_str(q2r['league_dot'][n])} |"
            for n in ["closed_by_presser", "closed_by_other", "presser_minus_other", *CHOICE_COV]
        ],
        "",
        f"20-match dot sets: {q2r['league_dot']['n_sets']:,}.",
        "",
        "## Q3 — descriptive",
        "",
        "Forward lane closed by the presser (rate [95 % CI], instants):",
        "",
        "| subtype | 0.30 m dot, 20 matches | measured, pose matches |",
        "|---|---|---|",
        *[
            f"| {s} | {v['rate']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] ({v['n']:,}) | "
            + (
                f"{q3r['measured_by_subtype'][s]['rate']:.3f} [{q3r['measured_by_subtype'][s]['lo']:.3f}, "
                f"{q3r['measured_by_subtype'][s]['hi']:.3f}] ({q3r['measured_by_subtype'][s]['n']:,})"
                if s in q3r["measured_by_subtype"]
                else "-"
            )
            + " |"
            for s, v in sorted(q3r["dot_by_subtype"].items())
        ],
        "",
        f"- Measured facing (vs ball) vs cos(provider `angle_of_engagement`): Spearman {q3r['angle_spearman']:+.3f} "
        f"({q3r['angle_n']:,} units; descriptive).",
        "- Outcome rates by forward lane closed by the presser (dot), no causal reading:",
        "",
        "| forward lane | force_backward | lost within 3 s |",
        "|---|---|---|",
        *[
            f"| {k} | {v['force_backward']['rate']:.3f} [{v['force_backward']['lo']:.3f}, {v['force_backward']['hi']:.3f}] "
            f"({v['force_backward']['n']:,}) | {v['lost_3s']['rate']:.3f} [{v['lost_3s']['lo']:.3f}, {v['lost_3s']['hi']:.3f}] |"
            for k, v in q3r["outcomes_by_fwd_closed"].items()
        ],
        "",
        "## Q4 — 2D bridge (pose matches, leave-one-match-out)",
        "",
        (
            f"{q4r['rows']:,} instants with the presser on the forward lane and a usable body ({q4r['closed_share']:.1%} "
            f"closed by the measured body; {q4r['fwd_instants_presser_not_on_lane']:,} forward-lane instants have the "
            f"presser off the lane, closed under no width). AUC: tracking-only model {q4r['auc_model']:.3f}, dot "
            f"closure alone {q4r['auc_dot_closed']:.3f}, perpendicular distance alone {q4r['auc_perp_only']:.3f}."
        )
        if q4r.get("auc_model") is not None
        else "Not estimable.",
        "",
        "## P1 — closing the forward lane at the press vs the carrier's progress (20 matches)",
        "",
        f"7c's regression with two exposures; {p1r['n_units']:,} units, {p1r['n_clusters']:,} clusters. "
        "Coefficients in metres of progress in 5 s, vs not closed.",
        "",
        "| term | coefficient (m) [95 % CI] |",
        "|---|---|",
        f"| presser closes the forward lane (0.30 m dot) | **{fmt_ci(p1r['presser'])}** |",
        f"| another defender closes it | {fmt_ci(p1r['other'])} |",
        f"| presser - other | {fmt_ci(p1r['presser_minus_other'])} |",
        f"| leave-one-match-out | {p1r['lomo']['negative']}/{p1r['lomo']['fits']} negative; range "
        f"{p1r['lomo']['min']:+.2f} to {p1r['lomo']['max']:+.2f} |",
        "",
        "Arms (presser coefficient; none decides):",
        "",
        "| arm | presser (m) [95 % CI] | other (m) [95 % CI] | units |",
        "|---|---|---|---|",
        *[
            f"| {k} | {fmt_ci(v['presser'])} | {fmt_ci(v['other'])} | {v['n_units']:,} |"
            for k, v in arms.items()
        ],
        "",
        "## P2 — is the presser's closing rate a trait? (20 matches)",
        "",
        f"Per player-match share of press instants in which the presser closes the forward lane (dot), >= "
        f"{cfg.engage.press.min_rows} instants; {p2r['player_matches']} player-matches.",
        "",
        "| variant | r_full [95 % CI] |",
        "|---|---|",
        f"| raw | {t1_str(p2r['t1']['a'])} |",
        f"| position removed | **{t1_str(p2r['t1']['b'])}** |",
        f"| position + team-match removed | {t1_str(p2r['t1']['c'])} |",
        "",
        "## P3 — does the closing rate (other matches) predict progress conceded over expected?",
        "",
        f"{p3r['n_rows']} player-matches, {p3r['n_players']} players (minimum detectable |r| {p3r['mdc']:.2f}). "
        f"Raw r {p3r['raw']['r']:+.3f} [{p3r['raw']['lo']:+.3f}, {p3r['raw']['hi']:+.3f}]; position removed "
        f"**{p3r['position_removed']['r']:+.3f} [{p3r['position_removed']['lo']:+.3f}, "
        f"{p3r['position_removed']['hi']:+.3f}]**. Note: Phase 7e found PCOE itself not stable across matches, "
        "which caps what any predictor of it can show.",
        "",
    ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    e = cfg.engage
    out_dir = cfg.paths.outputs_root / "phase7d"
    out_dir.mkdir(parents=True, exist_ok=True)
    root = cfg.paths.derived_root
    subtypes = list(e.press.subtypes)
    lanes_all = scan(root, "press_lanes").collect()
    shadow = scan(root, "press_shadow").collect()
    lanes = lanes_all.filter(pl.col("subtype").cast(pl.String).is_in(subtypes))
    pose_ids = list(cfg.data.pose_match_ids)
    pose_lanes = lanes.filter(pl.col("match_id").is_in(pose_ids))
    pose_shadow = shadow.filter(pl.col("match_id").is_in(pose_ids))
    units = scan(root, "engagements").collect()
    events = (
        scan(cfg.paths.parquet_root, "events")
        .select("match_id", "event_id", "angle_of_engagement")
        .collect()
    )
    eng = units.join(events, on=KEYS, how="left")

    dot = float(cfg.shadow.dot_width_m)
    flags_dot = press.lane_flags(lanes, shadow, dot, cfg)
    flags_meas = press.lane_flags(pose_lanes, pose_shadow, "width_measured_m", cfg)
    sub = lanes.select(*KEYS, "subtype").unique()
    inst_dot = press.instant_flags(flags_dot).join(sub, on=KEYS)
    inst_meas = press.instant_flags(flags_meas).join(sub, on=KEYS)

    res: dict = {}
    res["q1"] = q1(pose_lanes, pose_shadow, cfg)
    res["q2"] = q2(flags_meas, flags_dot, shadow, cfg)
    res["q3"] = q3(inst_dot.join(lanes.select(*KEYS, "possession_id").unique(), on=KEYS), inst_meas.join(lanes.select(*KEYS, "possession_id").unique(), on=KEYS), eng, cfg)  # fmt: skip
    res["q4"] = q4(pose_lanes, pose_shadow, units, cfg)
    log_stage(
        cfg.paths.outputs_root / "logs",
        "press_eval",
        "q",
        q1=res["q1"]["positive"],
        q2=res["q2"]["positive"],
    )

    rows7c = payoff.analysis_rows(primary_units(units, cfg))
    rows = p_rows(rows7c, inst_dot)
    res["p1"] = p1(rows, cfg)
    arms = {}
    meas_rows = p_rows(rows7c, inst_meas.filter(pl.col("fwd_presser_judged").fill_null(False)))
    arms["measured body (pose matches)"] = p1_fit(meas_rows, cfg)
    arms["dot on the same pose units"] = p1_fit(rows.join(meas_rows.select(KEYS), on=KEYS), cfg)
    wide = press.instant_flags(press.lane_flags(lanes, shadow, float(e.press.dot_width_arm_m), cfg))
    arms[f"{e.press.dot_width_arm_m:g} m dot"] = p1_fit(p_rows(rows7c, wide), cfg)
    loc = press.instant_flags(press.lane_flags(location_forward(lanes, cfg), shadow, dot, cfg))
    arms["location-value forward lane"] = p1_fit(p_rows(rows7c, loc), cfg)
    for h in e.horizon_arms_s:
        col = f"progress_{h:g}s_m"
        hr = p_rows(payoff.analysis_rows(primary_units(units, cfg), (col,)), inst_dot)
        arms[f"horizon {h:g} s"] = p1_fit(hr, cfg, col)
    res["p1_arms"] = arms
    order = match_order(cfg)
    res["p2"], pm = p2(rows, cfg, order)
    pm.write_parquet(out_dir / "close_rate_player_matches.parquet")
    res["p3"] = p3(rows7c, payoff.residuals(rows7c, cfg), pm, cfg)
    res["verdict"] = {"q": q_verdict(res), "p": p_verdict(res)}

    funnel = {}
    for f in sorted((out_dir / "funnel").glob("match_id=*.json")):
        for k, v in json.loads(f.read_text(encoding="utf-8")).items():
            if k != "match_id":
                funnel[k] = funnel.get(k, 0) + int(v)
    res["funnel"] = funnel
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    figure(res, FIG)
    REPORT.write_text(report(res, funnel, cfg), encoding="utf-8", newline="\n")
    log_stage(cfg.paths.outputs_root / "logs", "press_eval", "done", **res["verdict"])


if __name__ == "__main__":
    app()
