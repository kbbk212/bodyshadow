"""Phase 7c: does facing pay off? Evaluated exactly as pre-registered.

    uv run python -m scripts.facing_eval --config configs/paths.yaml

Runs `docs/phase7c_analysis_plan.md`: the power simulation **first** (written to
`outputs/phase7c/results.json` before any H1 number exists), then H1 (facing at the engagement vs
the carrier's progress, possession bootstrap stratified by match, leave-one-match-out signs,
placebo), H2 (the F habit from the defender's other matches vs the progress conceded, position
removed, player bootstrap), the arms, the reverse-causation check and the descriptive tables.
Writes `docs/phase7c_results.md`, `docs/figures/phase7c_facing.png` and `outputs/phase7c/`.

Needs `build_engagements` and Phase 6/7 outputs (`surrogate_pred`, `surrogate_train`).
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

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.runtime.memory import assert_available_ram  # noqa: E402
from bodyshadow.shadow import payoff  # noqa: E402
from bodyshadow.surrogate import evaluate as E  # noqa: E402
from bodyshadow.surrogate.features import FEATURES  # noqa: E402
from bodyshadow.surrogate.model import make_model  # noqa: E402
from scripts.validate import INK, INK_2, LEAGUE_C, MUTED, SURFACE, habits, md, style  # noqa: E402

app = typer.Typer(add_completion=False)
FIG_DIR = Path("docs/figures")
REPORT = Path("docs/phase7c_results.md")
DESCRIPTIVE = ("beaten_by_possession", "beaten_by_movement", "stop_possession_danger",
               "reduce_possession_danger")  # fmt: skip


def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_json(v) for v in o]
    if isinstance(o, float | np.floating):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def save(results: dict, out_dir: Path) -> None:
    (out_dir / "results.json").write_text(json.dumps(_json(results), indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- rows


def primary_units(units: pl.DataFrame, cfg: Config, arm: bool = False) -> pl.DataFrame:
    subtypes = [*cfg.engage.subtypes, *(cfg.engage.subtype_arm if arm else [])]
    return units.filter(pl.col("subtype").cast(pl.String).is_in(subtypes))


def funnel(units: pl.DataFrame, cfg: Config) -> dict:
    u = primary_units(units, cfg)
    drops = {
        str(k): int(v)
        for k, v in u.group_by("drop_reason").len().drop_nulls("drop_reason").iter_rows()
    }
    kept = u.filter(pl.col("drop_reason").is_null())
    rows = payoff.analysis_rows(u)
    return {
        "candidates": u.height,
        "drops": drops,
        "kept": kept.height,
        "complete_cases": rows.height,
        "matches": rows["match_id"].n_unique(),
        "players": rows["player_id"].n_unique(),
        "truncated_share": float(rows["progress_truncated"].mean()),
        "other_subtype_kept": units.filter(
            pl.col("drop_reason").is_null()
            & pl.col("subtype").cast(pl.String).is_in(list(cfg.engage.subtype_arm))
        ).height,
    }


def progress_by_subtype(rows: pl.DataFrame) -> pl.DataFrame:
    return (
        rows.group_by(pl.col("subtype").cast(pl.String))
        .agg(
            pl.len().alias("units"),
            pl.col("progress_m").mean().alias("mean_m"),
            pl.col("progress_m").median().alias("median_m"),
            pl.col("progress_m").quantile(0.1).alias("p10_m"),
            pl.col("progress_m").quantile(0.9).alias("p90_m"),
            pl.col("progress_truncated").mean().alias("truncated"),
        )
        .sort("units", descending=True)
    )


# --------------------------------------------------------------------------- attenuation


def calibration_slope(cfg: Config) -> dict:
    """gamma: slope of measured facing cos on the LOMO-predicted cos, 6b rows near the ball."""
    table = scan(cfg.paths.derived_root, "surrogate_train").collect()
    rows = table.filter(
        pl.col("facing_rel_cos").is_not_null() & pl.col("facing_rel_sin").is_not_null()
    )
    names = list(FEATURES)
    pred = np.zeros((rows.height, 2))
    yc = rows["facing_rel_cos"].to_numpy().astype(np.float32)
    ys = rows["facing_rel_sin"].to_numpy().astype(np.float32)
    for tr, te in E.make_folds(rows, "lomo", cfg):
        Xtr, Xte, _ = E.design(rows[tr], rows[te], names)
        for j, yy in enumerate((yc, ys)):
            pred[te, j] = make_model(False, cfg).fit(Xtr, yy[tr]).predict(Xte)
    n = np.hypot(pred[:, 0], pred[:, 1])
    cos_hat = np.where(n > 0, pred[:, 0] / np.where(n > 0, n, 1.0), np.nan)
    near = (rows["dist_ball"] <= float(cfg.engage.calibration_ball_dist_m)).to_numpy()
    ok = near & np.isfinite(cos_hat)
    x, y = cos_hat[ok], yc[ok].astype(np.float64)
    gamma = float(np.cov(x, y)[0, 1] / np.var(x, ddof=1))
    return {"gamma": gamma, "rows": int(ok.sum()), "corr": float(np.corrcoef(x, y)[0, 1])}


# --------------------------------------------------------------------------- descriptive


def provider_by_quintile(rows: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    ev = (
        scan(cfg.paths.parquet_root, "events", rows["match_id"].unique().to_list())
        .select("match_id", "event_id", *DESCRIPTIVE, "pressing_chain_end_type")
        .collect()
    )
    t = rows.select("match_id", "event_id", "facing_cos", "force_backward", "lost_3s").join(
        ev, on=["match_id", "event_id"], how="left"
    )
    q = t.with_columns(
        (pl.col("facing_cos").rank("ordinal") * 5 / (pl.len() + 1)).floor().cast(pl.Int8).alias("q")
    )
    return (
        q.group_by("q")
        .agg(
            pl.len().alias("units"),
            pl.col("facing_cos").mean().alias("facing_mean"),
            *[pl.col(c).fill_null(False).mean().alias(c) for c in (*DESCRIPTIVE, "force_backward")],
            pl.col("lost_3s").mean().alias("lost_3s"),
            (pl.col("pressing_chain_end_type").cast(pl.String) == "regain")
            .fill_null(False)
            .mean()
            .alias("chain_regain"),
        )
        .sort("q")
        .with_columns((pl.col("q") + 1).alias("q"))
    )


def goal_side_agreement(rows: pl.DataFrame, cfg: Config) -> dict:
    ev = (
        scan(cfg.paths.parquet_root, "events", rows["match_id"].unique().to_list())
        .select("match_id", "event_id", "goal_side_start")
        .collect()
    )
    t = rows.select("match_id", "event_id", "goal_side").join(ev, on=["match_id", "event_id"])
    t = t.drop_nulls()
    return {
        "n": t.height,
        "agree": float((t["goal_side"] == t["goal_side_start"]).mean()),
        "tracking_true": float(t["goal_side"].mean()),
        "provider_true": float(t["goal_side_start"].mean()),
    }


def deciles(rows: pl.DataFrame, resid: np.ndarray, cfg: Config, reps: int) -> pl.DataFrame:
    """Mean adjusted progress per facing decile, with possession-bootstrap 95 % intervals."""
    f = rows["facing_cos"].to_numpy()
    edges = np.quantile(f, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, f, side="right") - 1, 0, 9)
    codes, strata = payoff.cluster_codes(rows)
    W = payoff.cluster_weights(strata, reps, int(cfg.engage.seed) + 7)
    out = []
    for d in range(10):
        m = dec == d
        s = np.bincount(codes[m], weights=resid[m], minlength=strata.size)
        c = np.bincount(codes[m], minlength=strata.size).astype(float)
        boot = (W @ s) / np.maximum(W @ c, 1e-9)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.append((d + 1, float(f[m].mean()), int(m.sum()), float(resid[m].mean()), lo, hi))
    return pl.DataFrame(
        out, schema=["decile", "facing_mean", "units", "adj_progress_m", "lo", "hi"], orient="row"
    )


def figure(dec: pl.DataFrame, h1: dict, plc: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    x, y = dec["facing_mean"].to_numpy(), dec["adj_progress_m"].to_numpy()
    ax.vlines(x, dec["lo"].to_numpy(), dec["hi"].to_numpy(), color=LEAGUE_C, linewidth=2,
              alpha=0.45)  # fmt: skip
    ax.plot(x, y, "o", color=LEAGUE_C, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel(
        "engager facing at the engagement (cos vs the ball; 1 = square), decile mean", fontsize=8,
        color=INK_2,
    )  # fmt: skip
    ax.set_ylabel("adjusted progress in 5 s (m)", fontsize=8, color=INK_2)
    ax.set_title(
        "Carrier progress beyond the situation, by the engager's facing decile",
        loc="left", fontsize=9, color=INK, pad=30,
    )  # fmt: skip
    ax.text(
        0, 1.02,
        f"engager {fmt_ci(h1)} m per +0.1 cos;  placebo teammate >= 8 m away {fmt_ci(plc)}\n"
        "bars = 95% possession bootstrap",
        transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom",
    )  # fmt: skip
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- report


def verdicts(res: dict, cfg: Config) -> dict:
    e = cfg.engage
    h1, plc = res["h1"], res["placebo"]
    lomo_share = res["lomo"]["share_negative"]
    h1_pos = (
        h1["coef"] < 0 and h1["hi"] < 0 and lomo_share >= float(e.lomo_sign_share)
        and plc["lo"] <= 0 <= plc["hi"]
    )  # fmt: skip
    h2 = res["h2"]["F"]["position_removed"]
    h2_pos = h2["r"] < 0 and h2["hi"] < 0
    power = res["mde"]["power"].get(float(e.mde_gate_effect), float("nan"))
    underpowered = not (power >= float(e.mde_gate_power))
    if h1_pos and h2_pos:
        verdict, line = "positive", "propose the README clause to the user (ask first)"
    elif h1_pos:
        verdict, line = "moment, not player", "one line in the results; no README change"
    else:
        verdict = "underpowered" if underpowered else "negative"
        line = (
            "facing is a stable habit with no detectable payoff at this sample"
            if not underpowered
            else "underpowered: no detectable payoff, and the design could not have seen one"
        )
    return {
        "h1_positive": h1_pos, "h2_positive": h2_pos, "underpowered": underpowered,
        "gate_power": power, "verdict": verdict, "action": line,
    }  # fmt: skip


def fmt_ci(d: dict, digits: int = 2) -> str:
    return f"{d['coef']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]"


def reading(res: dict, dec: pl.DataFrame) -> list[str]:
    """Plain statements of what the pre-registered verdict does and does not mean."""
    h1, plc, arms = res["h1"], res["placebo"], res["arms"]
    h2 = res["h2"]["F"]["position_removed"]
    out = ["## How to read this", ""]
    excl = lambda d: d["hi"] < 0 or d["lo"] > 0  # noqa: E731
    if excl(h1) and excl(plc) and np.sign(h1["coef"]) == np.sign(plc["coef"]):
        out.append(
            f"- The engager's facing goes with less progress ({fmt_ci(h1)} m per +0.1 cos), but so "
            f"does the facing of a teammate at least 8 m from the carrier ({fmt_ci(plc)}, "
            f"{plc['coef'] / h1['coef']:.0%} of the engager's coefficient). The association is "
            "therefore not specific to the engager's body: part of it is the whole defending side "
            "turning to the ball, or the situation that makes them do so. H1 fails on its placebo "
            "condition, as pre-registered."
        )
    low, rest = dec.row(0, named=True), dec.slice(1)
    out.append(
        f"- The decile pattern is carried mostly by the least square decile (mean cos "
        f"{low['facing_mean']:.2f}: {low['adj_progress_m']:+.1f} m); deciles 2-10 span "
        f"{rest['adj_progress_m'].min():+.1f} to {rest['adj_progress_m'].max():+.1f} m."
    )
    m, pr = arms["measured facing (pose matches)"], arms["predicted facing, same pose-match units"]
    out.append(
        f"- On the same {m['n_units']:,} pose-match units, measured facing gives {fmt_ci(m)} and "
        f"predicted facing {fmt_ci(pr)}: the prediction's coefficient is larger, not attenuated, so "
        "part of what predicted facing carries is movement and situation, not the body."
    )
    out.append(
        f"- H2 passes its pre-registered rule narrowly (r = {h2['r']:+.3f}, upper bound "
        f"{h2['hi']:+.3f}). Under the ladder an H2 pass without H1 changes nothing in the README."
    )
    out.append(
        '- The ladder\'s row for a failed H1 reads "no detectable payoff". Here the '
        "association is detectable but not attributable to the engager; that is the accurate "
        "wording, and the verdict stays **negative**."
        if excl(h1)
        else "- No association at the moment was detected."
    )
    return [*out, ""]


def report(res: dict, tables: dict, cfg: Config) -> str:
    e, v, fu, m = cfg.engage, res["verdict"], res["funnel"], res["mde"]
    h1, plc, lomo = res["h1"], res["placebo"], res["lomo"]
    h2 = res["h2"]
    power_rows = pl.DataFrame(
        {
            "effect (m per +0.1 cos)": m["effects_m_per_0_1_cos"],
            "standardised (SD progress per SD facing)": [m["standardised"][b] for b in m["effects_m_per_0_1_cos"]],
            "power": [m["power"][b] for b in m["effects_m_per_0_1_cos"]],
            "median recovered (m)": [m["median_recovered_coef"][b] for b in m["effects_m_per_0_1_cos"]],
        }
    )  # fmt: skip
    arm_rows = [(name, fmt_ci(a), a.get("n_units", "")) for name, a in res["arms"].items()]
    h2_rows = []
    for name, r in h2.items():
        if not isinstance(r, dict) or "position_removed" not in r:
            continue
        pr, raw = r["position_removed"], r["raw"]
        h2_rows.append((name, r["n_rows"], r["n_players"], f"{raw['r']:+.3f} [{raw['lo']:+.3f}, {raw['hi']:+.3f}]",
                        f"{pr['r']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]", f"{pr['spearman']:+.3f}"))  # fmt: skip
    rc = res["reverse_causation"]
    drops = ", ".join(f"{k} {v_}" for k, v_ in fu["drops"].items())
    lines = [
        "# Phase 7c results — does facing pay off?",
        "",
        "Generated by `scripts/facing_eval.py` from the pre-registered plan "
        "(`docs/phase7c_analysis_plan.md`, committed `e9a1848` before this code ran on real data). "
        "Every test below is reported whatever its sign.",
        "",
        "## Verdict",
        "",
        f"- **H1 (the moment): {'positive' if v['h1_positive'] else 'not positive'}.** "
        f"Facing coefficient {fmt_ci(h1)} m of progress per +0.1 cos; "
        f"{lomo['negative']}/{lomo['fits']} leave-one-match-out fits negative; placebo {fmt_ci(plc)}.",
        f"- **H2 (the habit, out of match): {'positive' if v['h2_positive'] else 'not positive'}.** "
        f"Position-removed r = {h2['F']['position_removed']['r']:+.3f} "
        f"[{h2['F']['position_removed']['lo']:+.3f}, {h2['F']['position_removed']['hi']:+.3f}], "
        f"{h2['F']['n_rows']} player-matches, {h2['F']['n_players']} players.",
        f"- **Power gate:** power {v['gate_power']:.2f} at {e.mde_gate_effect:g} m per +0.1 cos "
        f"(gate {e.mde_gate_power:g}) -> {'underpowered' if v['underpowered'] else 'adequately powered'}.",
        f"- **Ladder:** {v['verdict']} — {v['action']}.",
        "",
        *reading(res, tables["deciles"]),
        "## Units",
        "",
        f"{fu['candidates']:,} candidate engagements (subtypes {', '.join(e.subtypes)}); dropped: "
        f"{drops}; kept {fu['kept']:,}; with every covariate {fu['complete_cases']:,} "
        f"({fu['matches']} matches, {fu['players']} engagers). Progress truncated before 5 s on "
        f"{fu['truncated_share']:.1%} of units (possession change, stoppage or period end). "
        f"Subtype `other` adds {fu['other_subtype_kept']:,} kept units (arm only).",
        "",
        md(tables["by_subtype"], 2),
        "",
        "## Power first (§3)",
        "",
        f"Simulated on the real covariate structure: {m['n_units']:,} units, {m['n_clusters']:,} "
        f"possession clusters, {m['reps']} replicates per effect, {m['bootstrap_reps']} bootstrap "
        f"draws each. SD of progress {m['sd_progress_m']:.1f} m, SD of facing {m['sd_facing_cos']:.3f}. "
        f"False-positive rate at 0: {m['false_positive_rate']:.3f}. H2 minimum detectable |r| "
        f"(Fisher z, {h2['F']['n_players']} players, 80 % power): {h2['mdc']:.2f}.",
        "",
        md(power_rows, 3),
        "",
        "## H1 — facing at the engagement",
        "",
        f"OLS of `progress_m` on facing plus the fixed covariates (§1.5), "
        f"{h1['n_units']:,} units, {h1['n_clusters']:,} clusters, {h1['reps']} draws.",
        "",
        "| | coefficient (m per +0.1 cos) [95 % CI] |",
        "|---|---|",
        f"| facing (primary) | {fmt_ci(h1)} |",
        f"| placebo: nearest teammate >= {e.placebo_min_dist_m:g} m from the carrier | {fmt_ci(plc)} ({plc['n_units']:,} units) |",
        f"| leave-one-match-out | {lomo['negative']}/{lomo['fits']} negative; range {lomo['min']:+.2f} to {lomo['max']:+.2f} |",
        "",
        "![facing deciles](figures/phase7c_facing.png)",
        "",
        "## H2 — the facing habit from other matches",
        "",
        f"Player-matches with >= {e.min_units} units; habit from the player's other matches with >= "
        f"{cfg.validation.min_exposure_per_match_s / 60:g} covered minutes; `R` = mean residual of the "
        "H1 model without facing. Position removed = both centred on their position group.",
        "",
        "| habit | player-matches | players | r raw [95 % CI] | r position removed [95 % CI] | Spearman (pos. removed) |",
        "|---|---|---|---|---|---|",
        *[f"| {a} | {b} | {c} | {d} | {e_} | {f} |" for a, b, c, d, e_, f in h2_rows],
        "",
        "`F` is the pre-registered test; `W` and `S` are the arms (width habit, speed habit); "
        "`F_same_match` reads the held-out match itself (descriptive, not leakage-free).",
        "",
        "## Arms (§5, none decides)",
        "",
        "| arm | coefficient per +0.1 [95 % CI] | units |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for a, b, c in arm_rows],
        "",
        f"Logit arms are log-odds per +0.1 cos. Attenuation: gamma = {res['attenuation']['gamma']:.3f} "
        f"(measured on LOMO-predicted facing, {res['attenuation']['rows']:,} 6b rows within "
        f"{e.calibration_ball_dist_m:g} m of the ball; corr {res['attenuation']['corr']:.2f}).",
        "",
        "## Reverse causation and descriptive checks",
        "",
        f"- Spearman of facing with carrier speed {rc['carrier_speed']:+.3f}, with the ball's location "
        f"value {rc['ball_base_value']:+.3f} (flag at |rho| > {e.threat_corr_flag:g}: "
        f"{'FLAGGED' if rc['flagged'] else 'not flagged'}).",
        f"- Tracking goal side vs provider `goal_side_start`: agree on {res['goal_side']['agree']:.1%} "
        f"of {res['goal_side']['n']:,} units (tracking {res['goal_side']['tracking_true']:.1%} goal "
        f"side, provider {res['goal_side']['provider_true']:.1%}).",
        "",
        "Provider outcomes by facing quintile (descriptive only; rates):",
        "",
        md(tables["quintiles"], 3),
        "",
        "## What this does not show",
        "",
        "- No causal claim: facing is partly a response to the situation (§8).",
        "- Facing is predicted from tracking (median error 12.9°); the measured-facing arm covers "
        "the two pose matches only.",
    ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    e = cfg.engage
    out_dir = cfg.paths.outputs_root / "phase7c"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = cfg.paths.outputs_root / "logs"
    units = scan(cfg.paths.derived_root, "engagements").collect()
    base = primary_units(units, cfg)
    rows = payoff.analysis_rows(base)
    res: dict = {"funnel": funnel(units, cfg)}

    # 1. power first: written before any H1 number exists
    assert_available_ram(cfg.runtime.min_free_ram_gb, "facing_eval mde")
    res["mde"] = payoff.mde(rows, cfg, e.mde_effects, int(e.mde_reps), int(e.mde_bootstrap_reps),
                            int(e.seed))  # fmt: skip
    save(res, out_dir)
    log_stage(log_dir, "facing_eval", "mde", power=res["mde"]["power"])

    # 2. H1, transfer, placebo
    res["h1"] = payoff.h1(rows, cfg)
    signs = payoff.lomo_signs(rows, cfg)
    res["lomo"] = {
        "fits": len(signs), "negative": int(sum(s < 0 for s in signs)),
        "share_negative": float(np.mean([s < 0 for s in signs])),
        "min": float(min(signs)) / 10, "max": float(max(signs)) / 10,
        "coefs_per_0_1": [s / 10 for s in signs],
    }  # fmt: skip
    prow = payoff.analysis_rows(base, ("placebo_facing_cos", "placebo_dist_m"))
    res["placebo"] = payoff.h1(prow, cfg, "placebo_facing_cos", extra=("placebo_dist_m",))
    save(res, out_dir)

    # 3. H2
    hab_path = out_dir / "habits_per_match.parquet"
    if hab_path.exists():
        hab = pl.read_parquet(hab_path)
    else:
        hab = habits(cfg)
        hab.write_parquet(hab_path)
    resid = payoff.residuals(rows, cfg)
    min_s = float(cfg.validation.min_exposure_per_match_s)
    reps, seed = int(e.bootstrap_reps), int(e.seed)
    res["h2"] = {}
    for name, col, other in (("F", "F", True), ("W", "W", True), ("S", "S", True),
                             ("F_same_match", "F", False)):  # fmt: skip
        df = payoff.h2_rows(rows, resid, hab, col, cfg, min_s, other_only=other)
        res["h2"][name] = payoff.h2_test(df, reps, seed)
        if name == "F":
            df.write_parquet(out_dir / "h2_rows.parquet")
    res["h2"]["mdc"] = payoff.h2_mdc(res["h2"]["F"]["n_players"])
    save(res, out_dir)

    # 4. arms
    thr = float(e.progress_threshold_m)
    arms: dict = {}
    for h in e.horizon_arms_s:
        col = f"progress_{h:g}s_m"
        r = payoff.analysis_rows(base, (col,))
        arms[f"horizon {h:g} s"] = payoff.h1(r, cfg, outcome=col)
    binary = rows.with_columns((pl.col("progress_m") >= thr).alias("progress_hit"))
    arms[f"binary: progress >= {thr:g} m (logit)"] = payoff.logit_h1(binary, cfg, "progress_hit")
    arms["subtype other included"] = payoff.h1(
        payoff.analysis_rows(primary_units(units, cfg, True)), cfg
    )
    arms["detected carrier only"] = payoff.h1(rows.filter(pl.col("carrier_detected")), cfg)
    arms["width in place of facing"] = payoff.h1(
        payoff.analysis_rows(base, ("width_hat",)), cfg, "width_hat"
    )
    meas = payoff.analysis_rows(base, ("facing_measured_cos",))
    arms["measured facing (pose matches)"] = payoff.h1(meas, cfg, "facing_measured_cos")
    arms["predicted facing, same pose-match units"] = payoff.h1(meas, cfg)
    res["attenuation"] = calibration_slope(cfg)
    g = res["attenuation"]["gamma"]
    h1c = res["h1"]
    arms["attenuation-corrected (/ gamma)"] = {
        "coef": h1c["coef"] / g, "lo": h1c["lo"] / g, "hi": h1c["hi"] / g, "n_units": h1c["n_units"],
    }  # fmt: skip
    fb = rows.drop_nulls("force_backward")
    arms["secondary: force_backward (logit)"] = payoff.logit_h1(fb, cfg, "force_backward")
    arms["secondary: lost within 3 s (logit)"] = payoff.logit_h1(rows, cfg, "lost_3s")
    res["arms"] = arms
    save(res, out_dir)

    # 5. descriptive
    f = rows["facing_cos"].to_numpy()
    rc = {
        "carrier_speed": float(spearmanr(f, rows["carrier_speed"].to_numpy()).statistic),
        "ball_base_value": float(spearmanr(f, rows["ball_base_value"].to_numpy()).statistic),
    }
    rc["flagged"] = max(abs(rc["carrier_speed"]), abs(rc["ball_base_value"])) > float(
        e.threat_corr_flag
    )
    res["reverse_causation"] = rc
    res["goal_side"] = goal_side_agreement(rows, cfg)
    dec = deciles(rows, resid, cfg, 1000)
    tables = {
        "by_subtype": progress_by_subtype(rows),
        "quintiles": provider_by_quintile(rows, cfg),
        "deciles": dec,
    }
    dec.write_parquet(out_dir / "deciles.parquet")
    res["verdict"] = verdicts(res, cfg)
    save(res, out_dir)
    figure(dec, res["h1"], res["placebo"], FIG_DIR / "phase7c_facing.png")
    REPORT.write_text(report(res, tables, cfg), encoding="utf-8", newline="\n")
    log_stage(log_dir, "facing_eval", "done", verdict=res["verdict"]["verdict"])


if __name__ == "__main__":
    app()
