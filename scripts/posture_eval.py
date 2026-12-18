"""Phase 7k: real 3D body positions at close range, evaluated as pre-registered.

    uv run python -m scripts.posture_eval --config configs/paths.yaml

Runs `docs/phase7k_analysis_plan.md`: the measurement gate; the power simulation **first** (written to
`outputs/phase7k/results.json` before Q1); Q1 (one same-defender model per body position, possession
bootstrap, Holm, each match alone, negative control, placebo, dose-response); Q2 (within a match); Q3 (the
tracking bridge); the arms. Writes `docs/phase7k_results.md`, `docs/figures/phase7k_{effects,bodies}.png` and
`outputs/phase7k/`. Needs `build_closeups`.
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

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.io.joints import JOINTS  # noqa: E402
from bodyshadow.metrics import reliability as R  # noqa: E402
from bodyshadow.pose.posture import FRESH, MEASURES  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow.engage import assert_no_provider_fields  # noqa: E402
from bodyshadow.shadow.payoff import (  # noqa: E402
    ClusterBoot,
    cluster_codes,
    cluster_weights,
    ols,
    rcs_basis,
    rcs_knots,
)
from bodyshadow.surrogate import evaluate as E  # noqa: E402
from bodyshadow.surrogate.features import FEATURES  # noqa: E402
from bodyshadow.surrogate.model import make_model  # noqa: E402
from scripts.facing_eval import _json  # noqa: E402
from scripts.validate import INK, INK_2, LEAGUE_C, MUTED, SURFACE, style  # noqa: E402

app = typer.Typer(add_completion=False)
FIG_EFFECTS = Path("docs/figures/phase7k_effects.png")
FIG_BODIES = Path("docs/figures/phase7k_bodies.png")
REPORT = Path("docs/phase7k_results.md")
NAMES = {"p1": "Side-on", "p2": "Crouch", "p3": "Lean", "p4": "Stance width", "p5": "Stagger",
         "p6": "Twist", "p7": "Facing (replication)", "knee": "Knee angle"}  # fmt: skip
PREDICTED = {"p1": -1, "p2": -1, "p3": 0, "p4": -1, "p5": -1, "p6": 0, "p7": -1}  # sign on progress
PLACEBO = ("p2", "p3", "p7")
NUMERIC = ("dist_carrier_m", "goal_side", "carrier_speed", "closing_speed", "n_def_between")
SKELETON = (("neck", "midHip"), ("midHip", "lKnee"), ("midHip", "rKnee"), ("lKnee", "lAnkle"), ("rKnee", "rAnkle"),
            ("lShoulder", "rShoulder"), ("neck", "nose"))  # fmt: skip


def kept(d: pl.DataFrame, variant: str = "3m") -> pl.DataFrame:
    return d.filter(
        (pl.col("variant").cast(pl.String) == variant) & pl.col("drop_reason").is_null()
    ).with_columns(pl.col("carrier_y_m").abs().alias("carrier_abs_y_m"))


def design(rows: pl.DataFrame, cfg: Config, exposures: tuple[str, ...] = (), player_fe: bool = True,
           speed: bool = True, extra: tuple[str, ...] = ()) -> tuple[np.ndarray, list[str]]:  # fmt: skip
    """Intercept, z-scored exposures, covariates, splines, phase and fixed effects (plan §4)."""
    e = cfg.engage
    cols, names = [np.ones(rows.height)], ["intercept"]
    for c in exposures:
        v = rows[c].cast(pl.Float64).to_numpy()
        s = v.std()
        cols.append((v - v.mean()) / (s if s > 0 else 1.0))
        names.append(c)
    num = [*NUMERIC, *extra, *(("defender_speed",) if speed else ())]
    for c in num:
        cols.append(rows[c].cast(pl.Float64).to_numpy())
        names.append(c)
    for c, df in (("carrier_x_m", e.spline_df_x), ("carrier_abs_y_m", e.spline_df_y)):
        x = rows[c].cast(pl.Float64).to_numpy()
        b = rcs_basis(x, rcs_knots(x, int(df)))
        cols.extend(b.T)
        names.extend(f"{c}_rcs{j}" for j in range(b.shape[1]))
    cats = (
        ["phase_type", "player_id"] if player_fe else ["phase_type", "match_id", "position_group"]
    )
    for c in cats:
        v = rows[c].cast(pl.String).to_numpy()
        for lev in sorted(set(v))[1:]:
            cols.append((v == lev).astype(np.float64))
            names.append(f"{c}={lev}")
    assert_no_provider_fields(names)
    return np.column_stack(cols), names


def boot_p(boot: np.ndarray) -> float:
    return float(min(1.0, 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())))


def fit(rows: pl.DataFrame, cfg: Config, exposure: str, outcome: str = "progress_m", reps: int | None = None,
        player_fe: bool = True, speed: bool = True, extra: tuple[str, ...] = ()) -> dict:  # fmt: skip
    """The coefficient per SD of `exposure`, with the match-stratified possession bootstrap."""
    po = cfg.posture
    r = rows.drop_nulls([exposure, outcome, *extra])
    X, names = design(r, cfg, (exposure,), player_fe, speed, extra)
    codes, strata = cluster_codes(r)
    W = cluster_weights(strata, int(reps or po.bootstrap_reps), int(po.seed))
    y = r[outcome].cast(pl.Float64).to_numpy()
    point, boot = ClusterBoot(X, codes, W, names.index(exposure)).coef(y)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"coef": float(point), "lo": float(lo), "hi": float(hi), "p": boot_p(boot), "n": r.height,
            "clusters": int(strata.size), "sd": float(r[exposure].cast(pl.Float64).std())}  # fmt: skip


def per_match(rows: pl.DataFrame, cfg: Config, m: str) -> dict[str, float]:
    out = {}
    for (mid,), g in rows.drop_nulls(m).group_by("match_id"):
        X, names = design(g, cfg, (m,))
        out[str(mid)] = float(ols(X, g["progress_m"].cast(pl.Float64).to_numpy())[names.index(m)])
    return out


def dose(rows: pl.DataFrame, cfg: Config, m: str, sign: float) -> dict:
    """Mean residual of the model without the measure, by quintile; steps in the estimate's direction."""
    r = rows.drop_nulls(m)
    X, _ = design(r, cfg)
    y = r["progress_m"].cast(pl.Float64).to_numpy()
    res = y - X @ ols(X, y)
    q = (r[m].rank("ordinal") * 5 / (r.height + 1)).floor().cast(pl.Int8).to_numpy()
    means = [float(res[q == i].mean()) for i in range(5)]
    steps = sum(np.sign(b - a) == np.sign(sign) for a, b in zip(means[:-1], means[1:], strict=True))
    return {
        "quintile_means": means,
        "steps": int(steps),
        "monotone": bool(steps >= int(cfg.posture.quintile_min_steps)),
    }


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down, monotone)."""
    order = sorted(ps, key=lambda k: ps[k])
    out, running, n = {}, 0.0, len(order)
    for i, k in enumerate(order):
        running = max(running, min(1.0, (n - i) * ps[k]))
        out[k] = running
    return out


# --------------------------------------------------------------------------- gate and power


def gate(rows: pl.DataFrame, still: pl.DataFrame, cfg: Config) -> dict:
    out = {}
    for m in MEASURES:
        noise = float(still[m].drop_nulls().median() or 0.0)
        spread = float(rows[m].drop_nulls().std() or 0.0)
        snr = spread / noise if noise > 0 else float("inf")
        out[m] = {"noise": noise, "spread": spread, "snr": snr, "passes": bool(snr >= float(cfg.posture.gate_snr)),
                  "still_pairs": int(still[m].drop_nulls().len()), "moments": int(rows[m].drop_nulls().len())}  # fmt: skip
    return out


def power(rows: pl.DataFrame, cfg: Config, m: str, k: int) -> dict:
    """Plant `b` m per SD (wild cluster residuals) and run the exact interval; two-sided at 0.05 / k."""
    pw = cfg.posture.power
    r = rows.drop_nulls(m)
    X, names = design(r, cfg, (m,))
    j = names.index(m)
    y = r["progress_m"].cast(pl.Float64).to_numpy()
    cov = np.delete(X, j, axis=1)
    yhat = cov @ ols(cov, y)
    resid, z = y - yhat, X[:, j]
    codes, strata = cluster_codes(r)
    boot = ClusterBoot(
        X, codes, cluster_weights(strata, int(pw["bootstrap_reps"]), int(cfg.posture.seed)), j
    )
    rng = np.random.default_rng(int(cfg.posture.seed) + 1)
    alpha = float(cfg.posture.holm_alpha) / max(k, 1)
    res = {}
    for b in pw["effects_m_per_sd"]:
        hits = 0
        for _ in range(int(pw["reps"])):
            s = rng.choice([-1.0, 1.0], size=strata.size)[codes]
            _, reps = boot.coef(yhat - float(b) * z + resid * s)
            hits += boot_p(reps) < alpha
        res[float(b)] = hits / int(pw["reps"])
    return res


# --------------------------------------------------------------------------- Q1 labels


def label(m: str, g: dict, q: dict, padj: float | None, pw: dict, cfg: Config) -> dict:
    """The verdict for one measure, plan §7."""
    if not g["passes"]:
        return {"label": "not measurable", "supported": False}
    sign, pred = np.sign(q["primary"]["coef"]), PREDICTED[m]
    same = len({np.sign(v) for v in q["by_match"].values()}) == 1 and sign in {
        np.sign(v) for v in q["by_match"].values()
    }
    if m == "p7":
        return {"label": "replication", "supported": False, "same_sign": same}
    sig = padj is not None and padj < float(cfg.posture.holm_alpha)
    direction = pred == 0 or sign == pred
    neg_ok = q["negative_control"]["lo"] <= 0 <= q["negative_control"]["hi"]
    plc = q.get("placebo")
    plc_ok = plc is None or plc["lo"] <= 0 <= plc["hi"]
    controls = {"negative_control": neg_ok, "placebo": plc_ok, "dose": q["dose"]["monotone"]}
    if sig and direction and same and all(controls.values()):
        lab = "supported"
    elif sig and direction and same:
        lab = "situation effect"
    elif sig and same and not direction:
        lab = "opposite to coaching"
    elif pw.get(float(cfg.posture.power["gate_effect"]), 0.0) < float(cfg.posture.power["gate"]):
        lab = "underpowered"
    else:
        lab = "not shown"
    return {"label": lab, "supported": lab == "supported", "same_sign": same, "controls": controls,
            "direction": bool(direction), "significant": bool(sig)}  # fmt: skip


# --------------------------------------------------------------------------- Q2, Q3


def within_match(rows: pl.DataFrame, cfg: Config, m: str) -> dict:
    po = cfg.posture
    r = rows.drop_nulls(m).with_columns(
        (pl.col(m) - pl.col(m).mean().over("position_group")).alias("_c"),
        pl.col("frame").alias("order"),
    )
    out = {}
    for name, col in (("raw", m), ("position_removed", "_c")):
        units = r.select(
            "player_id",
            "order",
            pl.col(col).cast(pl.Float64).alias("value"),
            pl.lit(1.0).alias("weight"),
        )
        res = R.reliability(
            units,
            float(po.min_half_moments),
            int(po.bootstrap_reps),
            int(po.halvings),
            int(po.seed),
        )
        out[name] = {k: res[k] for k in ("n", "r_half", "r_full", "r_full_lo", "r_full_hi")}
    return out


def bridge(rows: pl.DataFrame, cfg: Config, measures: list[str]) -> dict:
    names = list(FEATURES)
    feats = scan(cfg.paths.derived_root, "surrogate_features", list(cfg.data.pose_match_ids)).select(
        "match_id", "frame", "player_id", *names
    ).collect()  # fmt: skip
    keep = rows.select("match_id", "frame", "player_id", *measures).join(
        feats, on=["match_id", "frame", "player_id"]
    )
    mids = sorted(keep["match_id"].unique().to_list())
    out = {}
    for m in measures:
        d = keep.drop_nulls(m)
        r2s, pred = {}, []
        for test in mids:
            tr, te = d.filter(pl.col("match_id") != test), d.filter(pl.col("match_id") == test)
            Xtr, Xte, _ = E.design(tr, te, names)
            p = make_model(False, cfg).fit(Xtr, tr[m].to_numpy().astype(np.float32)).predict(Xte)
            r2s[str(test)] = E.r2(te[m].to_numpy(), p)
            pred.append(
                te.select("player_id", pl.col(m).alias("y")).with_columns(
                    pl.Series("p", np.asarray(p, np.float32))
                )
            )
        pp = (
            pl.concat(pred)
            .group_by("player_id")
            .agg(pl.col("y").mean(), pl.col("p").mean(), pl.len().alias("n"))
            .filter(pl.col("n") >= 5)
        )
        out[m] = {"r2": r2s, "passes": bool(min(r2s.values()) >= float(cfg.posture.bridge_min_r2)),
                  "player_corr": float(np.corrcoef(pp["y"], pp["p"])[0, 1]), "players": pp.height}  # fmt: skip
    return out


# --------------------------------------------------------------------------- report


def effects_figure(res: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    items = [m for m in MEASURES if res["gate"][m]["passes"]]
    y = np.arange(len(items))
    q = [res["q1"][m]["primary"] for m in items]
    ax.hlines(y, [v["lo"] for v in q], [v["hi"] for v in q], color=LEAGUE_C, linewidth=2.2)
    ax.plot([v["coef"] for v in q], y, "o", color=LEAGUE_C, markersize=7, markeredgecolor=SURFACE)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(y, [NAMES[m] for m in items])
    ax.invert_yaxis()
    ax.set_xlabel(
        "carrier progress in 5 s, per SD of the body position (m; 95% CI; < 0 = concedes less)",
        fontsize=8,
        color=INK_2,
    )
    ax.set_title(
        "Real body positions at close range, each defender vs themselves",
        loc="left",
        fontsize=9,
        color=INK,
    )
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def bodies_figure(rows: pl.DataFrame, cfg: Config, path: Path) -> None:
    """Two real skeletons: the kept moments nearest the 10th and 90th percentile of crouch (C4)."""
    r = rows.drop_nulls("p2")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.8), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, q, title in zip(
        axes, (0.1, 0.9), ("Upright (10th percentile)", "Low (90th percentile)"), strict=True
    ):
        target = r["p2"].quantile(q)
        row = (
            r.with_columns((pl.col("p2") - target).abs().alias("_d")).sort("_d").row(0, named=True)
        )
        ids = {JOINTS.index(n): n for pair in SKELETON for n in pair}
        pose = scan(cfg.paths.derived_root, "pose_clean", [row["match_id"]]).filter(
            (pl.col("frame") == row["frame"]) & (pl.col("player_id") == row["player_id"]) & pl.col("kp").is_in(list(ids))
        ).collect()  # fmt: skip
        pts = {
            ids[k]: (x / 100.0, y / 100.0, z / 100.0)
            for k, x, y, z in pose.select("kp", "x_cm", "y_cm", "z_cm").iter_rows()
        }
        hip = pts["midHip"]
        dx, dy = row["carrier_x_m"] - hip[0], row["carrier_y_m"] - hip[1]
        n = float(np.hypot(dx, dy)) or 1.0
        side = {
            k: ((v[0] - hip[0]) * dx / n + (v[1] - hip[1]) * dy / n, v[2]) for k, v in pts.items()
        }
        for a, b in SKELETON:
            if a in side and b in side:
                ax.plot(
                    [side[a][0], side[b][0]],
                    [side[a][1], side[b][1]],
                    color=LEAGUE_C,
                    linewidth=2.2,
                )
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.05, 2.0)
        ax.set_aspect("equal")
        ax.set_title(f"{title}: crouch {row['p2']:.2f}", loc="left", fontsize=9, color=INK)
        ax.set_xlabel("toward the carrier (m)", fontsize=8, color=INK_2)
        style(ax, "y")
    axes[0].set_ylabel("height (m)", fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def ci(d: dict, digits: int = 2) -> str:
    return f"{d['coef']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]"


def ladder(res: dict) -> dict:
    supported = [m for m in FRESH if res["labels"][m]["supported"]]
    bridged = [m for m in supported if res["q3"].get(m, {}).get("passes")]
    if not supported:
        line = "none supported: no coaching claim"
    elif not bridged:
        line = "a 3D-only finding: ask the user before any README change"
    else:
        line = "a finding, and the bridged positions are proposed for Phase 7j's list"
    return {"supported": supported, "bridged": bridged, "action": line}


def report(res: dict, cfg: Config) -> str:
    fu = res["funnel"]
    rows = []
    for m in MEASURES:
        g, lab = res["gate"][m], res["labels"][m]
        if not g["passes"]:
            rows.append(
                f"| {NAMES[m]} | {g['snr']:.1f} fail | - | - | - | - | - | - | - | **{lab['label']}** |"
            )
            continue
        q = res["q1"][m]
        plc = ci(q["placebo"]) if q.get("placebo") else "-"
        bm = " / ".join(f"{v:+.2f}" for v in q["by_match"].values())
        padj = res["holm"].get(m)
        rows.append(
            f"| {NAMES[m]} | {g['snr']:.1f} | {ci(q['primary'])} | {padj if padj is None else round(padj, 3)} | {bm} | "
            f"{ci(q['negative_control'])} | {plc} | {q['dose']['steps']}/4 | "
            f"{res['power'].get(m, {}).get(float(cfg.posture.power['gate_effect']), float('nan')):.2f} | **{lab['label']}** |"
        )
    effects = [float(x) for x in cfg.posture.power["effects_m_per_sd"]]
    p_rows = [
        f"| {NAMES[m]} | " + " | ".join(f"{res['power'][m][b]:.2f}" for b in effects) + " |"
        for m in res["power"]
    ]
    q2 = [
        f"| {NAMES[m]} | {v['raw']['n']} | {v['raw']['r_full']:+.2f} [{v['raw']['r_full_lo']:+.2f}, {v['raw']['r_full_hi']:+.2f}] | "
        f"{v['position_removed']['r_full']:+.2f} [{v['position_removed']['r_full_lo']:+.2f}, {v['position_removed']['r_full_hi']:+.2f}] |"
        for m, v in res["q2"].items()
    ]
    q3 = [
        f"| {NAMES[m]} | "
        + " / ".join(f"{x:+.2f}" for x in v["r2"].values())
        + f" | {v['player_corr']:+.2f} ({v['players']}) | {'pass' if v['passes'] else 'fail'} |"
        for m, v in res["q3"].items()
    ]
    arm_names = list(next(iter(res["arms"].values())))
    arms = [
        f"| {NAMES[m]} | " + " | ".join(ci(v[a]) if a in v else "-" for a in arm_names) + " |"
        for m, v in res["arms"].items()
    ]
    sec = [
        f"| {NAMES[m]} | {ci(v['lost_3s'], 3)} | {v['shot_low']:.3f} / {v['shot_high']:.3f} |"
        for m, v in res["secondary"].items()
    ]
    lad = res["ladder"]
    inc = res["included"]
    return "\n".join([
        "# Phase 7k results — body positioning at close range",
        "",
        "Generated by `scripts/posture_eval.py` from the pre-registered plan (`docs/phase7k_analysis_plan.md`, committed "
        "`c116615` before this code existed; clarifications C1–C5 written before this run). Coefficients are metres of "
        "carrier progress in 5 s per SD of the body position, each defender compared with themselves. Negative = concedes less.",
        "",
        "## Verdict",
        "",
        f"- **Supported:** {', '.join(NAMES[m] for m in lad['supported']) or 'none'}.",
        f"- **Ladder:** {lad['action']}.",
        "- No per-player ranking is produced at any outcome. Associations only.",
        "",
        "## Sample",
        "",
        f"{fu['moments']:,} close-range moments over the two pose matches; dropped: "
        + ", ".join(f"{k} {v}" for k, v in fu["drops"].items())
        + f"; kept **{fu['kept']:,}**, {fu['players']} players ({fu['players_10']} with >= 10 moments), {fu['clusters']:,} possessions. "
        f"Median distance {fu['median_dist']:.2f} m. Kept vs dropped: carrier |x| mean {inc['kept_abs_x']:.1f} vs {inc['dropped_abs_x']:.1f} m.",
        "",
        "## Results by body position",
        "",
        "| position | gate SNR | effect per SD [95 % CI] | Holm p | match 1 / match 2 | negative control | placebo | dose steps | power at 1 m | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "![effects](figures/phase7k_effects.png)",
        "",
        "The CI is the range of effects not ruled out. Facing is outside the Holm count (seen in Phase 7c).",
        "",
        "## Power (written before Q1)",
        "",
        f"Share of {cfg.posture.power['reps']} replicates detected, two-sided at 0.05 / {res['holm_k']}. Effects in m per SD.",
        "",
        "| position | " + " | ".join(f"{b:g}" for b in effects) + " |",
        "|---|" + "---|" * len(effects),
        *p_rows,
        "",
        "## Secondary",
        "",
        "| position | lost within 3 s per SD [95 % CI] | shot within 10 s: bottom / top third (no test) |",
        "|---|---|---|",
        *sec,
        "",
        "## Q2 — consistent within a match? (odd vs even moments; not a trait)",
        "",
        "| position | players | r_full raw [95 % CI] | r_full position removed [95 % CI] |",
        "|---|---|---|---|",
        *q2,
        "",
        "## Q3 — can tracking estimate it in the other match?",
        "",
        f"Passes at out-of-match R² >= {cfg.posture.bridge_min_r2:g} both ways.",
        "",
        "**Too weak to decide:** this check trained on about 450 rows and failed even on facing, which Phase 6 estimates from about 92,000. Phase 7l redoes it with about 45,000 training rows (`docs/phase7l_results.md`).",
        "",
        "| position | R² each way | player-mean correlation (players) | bridge |",
        "|---|---|---|---|",
        *q3,
        "",
        "## Arms (none decides)",
        "",
        "| position | " + " | ".join(arm_names) + " |",
        "|---|" + "---|" * len(arm_names),
        *arms,
        "",
        f"Knee angle (arm for crouch; higher = straighter): {ci(res['knee'])}.",
        "",
        "![bodies](figures/phase7k_bodies.png)",
        "",
    ]) + "\n"  # fmt: skip


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    po = cfg.posture
    out_dir = cfg.paths.outputs_root / "phase7k"
    log_dir = cfg.paths.outputs_root / "logs"
    d = scan(cfg.paths.derived_root, "closeups").collect()
    rows = kept(d)
    still = pl.concat([pl.read_parquet(f) for f in sorted((out_dir / "still").glob("*.parquet"))])
    primary_all = d.filter(pl.col("variant").cast(pl.String) == "3m")
    pp = rows.group_by("match_id", "player_id").len()
    res: dict = {
        "funnel": {
            "moments": primary_all.height,
            "drops": {str(k): int(v) for k, v in primary_all.group_by("drop_reason").len().drop_nulls("drop_reason").iter_rows()},
            "kept": rows.height, "players": pp.height, "players_10": int((pp["len"] >= 10).sum()),
            "clusters": rows.select("match_id", "possession_id").unique().height,
            "median_dist": float(rows["dist_carrier_m"].median()),
        },
        "included": {
            "kept_abs_x": float(rows["carrier_x_m"].abs().mean()),
            "dropped_abs_x": float(primary_all.filter(pl.col("drop_reason").is_not_null())["carrier_x_m"].abs().mean() or float("nan")),
        },
    }  # fmt: skip

    # 1. gate, then power, written before Q1
    res["gate"] = gate(rows, still, cfg)
    passing = [m for m in MEASURES if res["gate"][m]["passes"]]
    fresh = [m for m in FRESH if m in passing]
    res["holm_k"] = len(fresh)
    res["power"] = {m: power(rows, cfg, m, len(fresh)) for m in passing}
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(
        log_dir, "posture_eval", "power", gate={m: res["gate"][m]["passes"] for m in MEASURES}
    )

    # 2. Q1
    res["q1"] = {}
    for m in passing:
        q = {"primary": fit(rows, cfg, m), "by_match": per_match(rows, cfg, m),
             "negative_control": fit(rows, cfg, m, "progress_before_m")}  # fmt: skip
        q["dose"] = dose(rows, cfg, m, q["primary"]["coef"])
        if m in PLACEBO:
            q["placebo"] = fit(rows, cfg, f"placebo_{m}", extra=("placebo_dist_m",))
        res["q1"][m] = q
    res["holm"] = holm({m: res["q1"][m]["primary"]["p"] for m in fresh})
    res["labels"] = {
        m: label(m, res["gate"][m], res["q1"].get(m, {}), res["holm"].get(m), res["power"].get(m, {}), cfg)
        for m in MEASURES
    }  # fmt: skip
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")

    # 3. secondary, Q2, Q3, arms
    res["secondary"] = {}
    r2 = rows.with_columns(pl.col("lost_3s").cast(pl.Float64).alias("lost"))
    for m in passing:
        v = r2.drop_nulls(m)
        lo_q, hi_q = v[m].quantile(1 / 3), v[m].quantile(2 / 3)
        res["secondary"][m] = {
            "lost_3s": fit(r2, cfg, m, "lost"),
            "shot_low": float(v.filter(pl.col(m) <= lo_q)["shot_10s"].mean()),
            "shot_high": float(v.filter(pl.col(m) >= hi_q)["shot_10s"].mean()),
        }
    res["q2"] = {m: within_match(rows, cfg, m) for m in passing}
    res["q3"] = bridge(rows, cfg, passing)
    arm_rows = {f"{a:g} m": kept(d, f"{a:g}m") for a in po.close_arms_m}
    arm_rows |= {
        "provider engagements": kept(d, "engagement"),
        "settled +0.4 s": kept(d, "3m_settle"),
    }
    res["arms"] = {}
    for m in passing:
        v = {k: fit(r, cfg, m) for k, r in arm_rows.items()}
        v["no player effects"] = fit(rows, cfg, m, player_fe=False)
        v["no speed"] = fit(rows, cfg, m, speed=False)
        v["advancing carrier"] = fit(
            rows.filter(pl.col("carrier_advancing").fill_null(False)), cfg, m
        )
        res["arms"][m] = v
    res["knee"] = fit(rows, cfg, "knee")
    res["ladder"] = ladder(res)
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    effects_figure(res, FIG_EFFECTS)
    bodies_figure(rows, cfg, FIG_BODIES)
    REPORT.write_text(report(res, cfg), encoding="utf-8", newline="\n")
    log_stage(log_dir, "posture_eval", "done", supported=res["ladder"]["supported"])


if __name__ == "__main__":
    app()
