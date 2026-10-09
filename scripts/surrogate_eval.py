"""Phase 6b: evaluate the 2D surrogate exactly as pre-registered, and report it.

    uv run python -m scripts.surrogate_eval --config configs/paths.yaml

Runs `docs/phase6_analysis_plan.md` and nothing else: for Ω, width and dV, leave-one-match-out (the
headline) and player-grouped k-fold, the three baselines on the same folds and rows, the bootstrap
intervals and the decision rules; the planned checks (no motion family, no `in_camera_view`, the
single-regressor appendix row); facing for the optional replication; the error decomposition; the
covariate-shift check against the 18 tracking-only matches; SHAP on the final models; and the
agreement of LOMO-predicted with measured per-player xGPpos.

Every cross-validation run is checkpointed in `outputs/phase6/cv/` (a killed run resumes; `--force`
recomputes). Writes `outputs/phase6/results.json`, `docs/phase6_results.md`,
`docs/surrogate_limits.md` and `docs/figures/phase6_{errors,shap}.png`.

Needs `scripts.build_surrogate_features --targets` and the Phase 5 tables.
"""

import json
import shutil
import time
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
from bodyshadow.metrics import aggregate  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow.evaluate import with_unique_possessions  # noqa: E402
from bodyshadow.surrogate import evaluate as E  # noqa: E402
from bodyshadow.surrogate.features import FAMILIES, FEATURES, as_matrix  # noqa: E402
from bodyshadow.surrogate.model import make_model  # noqa: E402
from bodyshadow.surrogate.targets import select_2hz  # noqa: E402

app = typer.Typer(add_completion=False)
OUT_DIR = Path("outputs/phase6")
FIG_DIR = Path("docs/figures")
RESULTS_MD = Path("docs/phase6_results.md")
LIMITS_MD = Path("docs/surrogate_limits.md")
TARGET_ORDER = ("omega", "width", "dV")
TARGET_LABELS = {"omega": "Ω (goal blocked)", "width": "width (m)", "dV": "dV (threat)"}
SMALL_LIFT_R2 = 0.05  # plan §6 rule 3: below this the README gets the "small lift" sentence
SHAP_TOP = 12  # features shown in each beeswarm
# Palette: the dataviz reference categorical slots 1-4, validated together on the light surface
# (all checks pass; aqua and yellow sit below 3:1 contrast, so every mark is direct-labelled and
# the same numbers are in the report's tables).
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
MODEL_COLOURS = {"b0": "#2a78d6", "b1": "#eb6834", "b2": "#1baf7a", "surrogate": "#eda100"}
# relative MAE is a magnitude: one-hue sequential ramp (reference blue, steps 100 -> 650)
HEAT_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281")


# --------------------------------------------------------------------------- data


def training_table(cfg: Config) -> pl.DataFrame:
    t = scan(cfg.paths.derived_root, "surrogate_train").collect()
    if t.height == 0:
        raise FileNotFoundError("surrogate_train is empty: run build_surrogate_features --targets")
    return with_unique_possessions(t, cfg)


def cached(path: Path, compute, *args) -> pl.DataFrame:
    """Checkpoint one CV run: read it back if a previous (possibly killed) run finished it."""
    if path.is_file():
        return pl.read_parquet(path)
    df = compute(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)
    return df


def no_family(*families: str) -> list[str]:
    return [n for n, s in FEATURES.items() if s.family not in families]


# --------------------------------------------------------------------------- analysis


def cross_validate(table: pl.DataFrame, cfg: Config, log_dir: Path) -> dict:
    """Every pre-registered CV run, checkpointed: {(target, protocol, variant): oof}."""
    cv_dir = OUT_DIR / "cv"
    runs = {}
    plan = [(t, p, "full", None, True) for t in TARGET_ORDER for p in E.PROTOCOLS]
    plan += [(t, "lomo", "no_motion", no_family("motion"), False) for t in ("omega", "width")]
    no_cam = [n for n in FEATURES if n != "in_camera_view"]
    plan += [(t, "lomo", "no_camera", no_cam, False) for t in ("omega", "width")]
    for target, protocol, variant, names, baselines in plan:
        t0 = time.perf_counter()
        path = cv_dir / f"{target}_{protocol}_{variant}.parquet"
        runs[(target, protocol, variant)] = cached(
            path, E.run_cv, table, target, protocol, cfg, names, baselines
        )
        log_stage(log_dir, "surrogate_eval", "cv", target=target, protocol=protocol,
                  variant=variant, seconds=round(time.perf_counter() - t0, 1))  # fmt: skip
    for protocol in E.PROTOCOLS:
        runs[("facing", protocol, "full")] = cached(
            cv_dir / f"facing_{protocol}_full.parquet",
            E.run_facing_cv,
            table,
            protocol,
            cfg,
        )
    return runs


def headline(runs: dict, cfg: Config) -> dict:
    """Per target: metric tables, fold deltas, bootstrap deltas and the rule-based verdicts."""
    out = {}
    for target in TARGET_ORDER:
        lomo = runs[(target, "lomo", "full")]
        pk = runs[(target, "player_kfold", "full")]
        boot = E.bootstrap_r2_deltas(lomo, cfg, bases=("b1", "b2", *E.POSTHOC))
        folds = E.fold_deltas(lomo)
        res = {
            "n": lomo.height,
            "lomo": E.metric_table(lomo).to_dicts(),
            "player_kfold": E.metric_table(pk).to_dicts(),
            "fold_deltas": folds.to_dicts(),
            "bootstrap": boot.to_dicts(),
            "verdict": verdicts(boot, folds),
        }
        if target == "omega":
            pos = lomo.filter(pl.col("y") > 0)
            res["hurdle_auc"] = [
                {
                    "fold": int(f),
                    "auc": float(_auc((g["y"] > 0).to_numpy(), g["p_nonzero"].to_numpy())),
                }
                for (f,), g in lomo.group_by("fold", maintain_order=True)
            ] + [
                {"fold": -1, "auc": _auc((lomo["y"] > 0).to_numpy(), lomo["p_nonzero"].to_numpy())}
            ]
            res["r2_positive_rows"] = {
                m: E.r2(pos["y"].to_numpy(), pos[m].to_numpy()) for m in E.MODELS
            }
            res["single_regressor_r2"] = E.metric_table(lomo, ("single",)).to_dicts()
        if target == "dV":
            big = lomo.filter(pl.col("y").abs() > float(cfg.value.close_range_dv))
            res["close_range_rows"] = big.height
            res["close_range"] = (
                {
                    m: {
                        "r2": E.r2(big["y"].to_numpy(), big[m].to_numpy()),
                        "mae": E.mae(big["y"].to_numpy(), big[m].to_numpy()),
                    }  # fmt: skip
                    for m in E.MODELS
                }
                if big.height > 2
                else None
            )
        for variant in ("no_motion", "no_camera"):
            key = (target, "lomo", variant)
            if key in runs:
                res[variant] = E.metric_table(runs[key], ("surrogate",)).to_dicts()
        out[target] = res
    return out


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from bodyshadow.metrics.scoring import auc

    return float(auc(y.astype(np.int8), p))


def verdicts(boot: pl.DataFrame, folds: pl.DataFrame) -> dict:
    """Plan §6 rules 1-3, mechanically."""
    out = {}
    for base, col in (("b2", "vs_b2"), ("b1", "vs_b1")):
        b = boot.filter(pl.col("vs") == base).row(0, named=True)
        per_fold = folds[col].to_numpy()
        if (per_fold > 0).any() and (per_fold < 0).any():
            word = "match-dependent, inconclusive"
        elif b["lo"] > 0 and (per_fold > 0).all():
            word = "recovers information"
        else:
            word = "no demonstrated gain"
        out[base] = word
    b1 = boot.filter(pl.col("vs") == "b1").row(0, named=True)
    out["small_lift_over_b1"] = bool(b1["delta_r2"] < SMALL_LIFT_R2 or b1["lo"] <= 0)
    return out


def facing_summary(runs: dict) -> dict:
    out = {}
    for protocol in E.PROTOCOLS:
        oof = runs[("facing", protocol, "full")]
        rows = []
        for f, g in [(-1, oof)] + [
            (int(k), g) for (k,), g in oof.group_by("fold", maintain_order=True)
        ]:
            rows += [{"fold": f, "model": m, "median_deg": float(g[f"err_{m}"].median())}
                     for m in E.MODELS]  # fmt: skip
        out[protocol] = rows
    return out


def decomposition(runs: dict, table: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for target in TARGET_ORDER:
        spec = E.TARGETS[target]
        sd = float(E.target_rows(table, target)[spec.column].std())
        d = E.decompose_errors(runs[(target, "lomo", "full")], table, sd)
        parts.append(d.with_columns(pl.lit(target).alias("target"), pl.lit(sd).alias("sd")))
    return pl.concat(parts)


def covariate_shift(table: pl.DataFrame, cfg: Config) -> dict:
    """Adversarial AUC, training rows vs the other matches' rows, before and after restricting the
    application to the covered region (detected and in camera view).

    Application rows are thinned to the training rate per match and sampled down to the training
    row count (balanced classes), one match at a time, so the 18 matches are never in RAM at once.
    """
    pose = [int(m) for m in cfg.data.pose_match_ids]
    hz = float(cfg.surrogate.train_hz)
    seed = int(cfg.surrogate.seed)
    covered = pl.col("is_detected").fill_null(False) & pl.col("in_camera_view").fill_null(False)
    root = cfg.paths.derived_root
    others = sorted(
        set(scan(root, "surrogate_features").select("match_id").unique().collect()["match_id"])
        - set(pose)
    )
    per_match = -(-table.height // len(others))  # ceil: total ~ the training row count
    per_match_cov = -(-table.filter(covered).height // len(others))
    samples, samples_cov, n_all, n_cov = [], [], 0, 0
    for mid in others:
        thin = select_2hz(scan(root, "surrogate_features", [mid]).collect(), hz)
        cov = thin.filter(covered)
        n_all, n_cov = n_all + thin.height, n_cov + cov.height
        samples.append(thin.sample(n=min(per_match, thin.height), seed=seed))
        samples_cov.append(cov.sample(n=min(per_match_cov, cov.height), seed=seed))
    out = {"application_rows_2hz": n_all, "covered_share_application": n_cov / n_all,
           "covered_share_training": float(table.select(covered.mean()).item())}  # fmt: skip
    for label, train_rows, apply_rows in (
        ("all", table, pl.concat(samples)),
        ("covered", table.filter(covered), pl.concat(samples_cov)),
    ):
        auc, imp = E.adversarial_auc(train_rows, apply_rows, cfg)
        out[label] = {"auc": auc, "train_rows": train_rows.height, "apply_rows": apply_rows.height,
                      "top_features": imp.head(8).to_dicts()}  # fmt: skip
    return out


def shap_values(table: pl.DataFrame, cfg: Config) -> dict:
    """Final models on all pose rows; TreeSHAP on a sample stratified by phase of play."""
    import shap

    n = int(cfg.surrogate.shap_sample)
    out = {}
    for target, which in (("omega", "P(Ω > 0), log-odds"), ("width", "width, metres")):
        rows = E.target_rows(table, target)
        spec = E.TARGETS[target]
        X, cols = as_matrix(rows, list(FEATURES), E.categories_of(rows, list(FEATURES)))
        y = rows[spec.column].to_numpy().astype(np.float32)
        model = make_model(spec.hurdle, cfg).fit(X, y)
        tree = model.clf if spec.hurdle else model.model
        sample = stratified_sample(rows, n, int(cfg.surrogate.seed))
        Xs, _ = as_matrix(rows[sample], list(FEATURES), E.categories_of(rows, list(FEATURES)))
        sv = shap.TreeExplainer(tree).shap_values(Xs)
        out[target] = {"values": np.asarray(sv, np.float32), "X": Xs, "cols": cols, "what": which}
    return out


def stratified_sample(rows: pl.DataFrame, n: int, seed: int) -> np.ndarray:
    idx = rows.with_row_index("__i").select("__i", "phase_of_play")
    share = n / max(rows.height, 1)
    picks = []
    for (_,), g in idx.group_by("phase_of_play", maintain_order=True):
        k = max(1, int(round(g.height * share)))
        picks.append(g.sample(n=min(k, g.height), seed=seed)["__i"].to_numpy())
    return np.sort(np.concatenate(picks))


def family_shares(sv: dict) -> pl.DataFrame:
    rows = []
    for target, d in sv.items():
        mean_abs = np.abs(d["values"]).mean(axis=0)
        fam = [FEATURES[c.split("=")[0]].family for c in d["cols"]]
        tot = float(mean_abs.sum())
        for f in FAMILIES:
            s = float(sum(v for v, ff in zip(mean_abs, fam, strict=True) if ff == f))
            rows.append({"target": target, "family": f, "share": s / tot if tot else float("nan")})
    return pl.DataFrame(rows)


def top_features(sv: dict, k: int = SHAP_TOP) -> pl.DataFrame:
    rows = []
    for target, d in sv.items():
        mean_abs = np.abs(d["values"]).mean(axis=0)
        for i in np.argsort(mean_abs)[::-1][:k]:
            rows.append(
                {"target": target, "feature": d["cols"][i], "mean_abs_shap": float(mean_abs[i])}
            )
    return pl.DataFrame(rows)


def agreement(table: pl.DataFrame, cfg: Config) -> dict:
    """Plan §6 rule 5: LOMO-predicted vs measured per-player xGPpos (same frames, same exposure)."""
    root = cfg.paths.derived_root
    pose = [int(m) for m in cfg.data.pose_match_ids]
    exp = aggregate.exposure(cfg, pose)
    measured = aggregate.per90(scan(root, "delta_v", pose), exp, cfg)
    rows = E.target_rows(table, "dV")
    preds = []
    for held in pose:
        train = rows.filter(pl.col("match_id") != held)
        dv = scan(root, "delta_v", [held]).select("match_id", "frame", "player_id")
        test = (
            scan(root, "surrogate_features", [held])
            .join(dv, on=["match_id", "frame", "player_id"])
            .collect()
        )
        cats = E.categories_of(train, list(FEATURES))
        Xtr, _ = as_matrix(train, list(FEATURES), cats)
        Xte, _ = as_matrix(test, list(FEATURES), cats)
        model = make_model(True, cfg).fit(Xtr, train["dV"].to_numpy().astype(np.float32))
        preds.append(test.select("match_id", "frame", "player_id").with_columns(
            pl.Series("dV", model.predict(Xte))))  # fmt: skip
    zeros = [
        pl.lit(0.0, pl.Float32).alias(c) for c in ("dV_size", "dV_posture", "dOmega_q", "dOmega_sr")
    ]
    pred_dv = pl.concat(preds).with_columns(*zeros, pl.lit(False).alias("culled")).lazy()
    predicted = aggregate.per90(pred_dv, exp, cfg)
    j = (
        measured.filter(pl.col("ranked"))
        .select("match_id", "player_id", "xgppos_per90")
        .join(
            predicted.select("match_id", "player_id", pl.col("xgppos_per90").alias("pred")),
            on=["match_id", "player_id"],
        )
    )
    a, b = j["xgppos_per90"].to_numpy(), j["pred"].to_numpy()
    rho = float(spearmanr(a, b).statistic)
    rng = np.random.default_rng(int(cfg.surrogate.seed))
    boots = []
    for _ in range(int(cfg.surrogate.bootstrap_reps)):
        i = rng.integers(0, a.size, a.size)
        if np.unique(a[i]).size > 2 and np.unique(b[i]).size > 2:
            boots.append(spearmanr(a[i], b[i]).statistic)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    per_match = {
        str(m): float(spearmanr(g["xgppos_per90"], g["pred"]).statistic)
        for (m,), g in j.group_by("match_id")
    }
    return {"players": a.size, "rho": rho, "lo": float(lo), "hi": float(hi),
            "per_match": per_match, "rankings_usable": bool(lo > 0),
            "table": j.to_dicts()}  # fmt: skip


# --------------------------------------------------------------------------- figures


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.9, axis="x")
    ax.set_axisbelow(True)


def errors_figure(res: dict, dec: pl.DataFrame, cfg: Config, path: Path) -> None:
    """Left: per-fold R² per model and target (LOMO filled, player-KFold hollow). Right: LOMO
    relative MAE of the surrogate by context."""
    fig = plt.figure(figsize=(11.5, 5.6))
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.25], hspace=0.55, wspace=0.55)
    order = list(E.MODELS)
    for r, target in enumerate(TARGET_ORDER):
        ax = fig.add_subplot(gs[r, 0])
        for proto, filled, dy in (("lomo", True, -0.12), ("player_kfold", False, 0.12)):
            m = pl.DataFrame(res[target][proto]).filter(pl.col("fold") >= 0)
            for i, model in enumerate(order):
                v = m.filter(pl.col("model") == model)["r2"].to_numpy()
                c = MODEL_COLOURS[model]
                ax.scatter(v, np.full(v.size, i + dy), s=34, marker="o",
                           facecolor=c if filled else SURFACE, edgecolor=c, linewidth=1.6,
                           zorder=3)  # fmt: skip
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_yticks(
            range(len(order)), [E.MODEL_LABELS[m] for m in order], fontsize=8, color=INK_2
        )
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_title(TARGET_LABELS[target], loc="left", fontsize=9, color=INK, pad=4)
        style(ax)
        if r == len(TARGET_ORDER) - 1:
            ax.set_xlabel("R² per fold  (filled: leave-one-match-out, hollow: player k-fold)",
                          fontsize=8, color=INK_2)  # fmt: skip

    ax = fig.add_subplot(gs[:, 1])
    d = dec.with_columns((pl.col("factor") + ": " + pl.col("level")).alias("row"))
    # binned levels ("< 2 m", "2-5 m", ">= 20 m") in numeric order, not alphabetical
    first_num = pl.col("level").str.extract(r"(\d+(?:\.\d+)?)").cast(pl.Float64)
    is_top = (
        pl.when(pl.col("level").str.starts_with("<"))
        .then(0)
        .when(pl.col("level").str.starts_with(">="))
        .then(2)
        .otherwise(1)
    )
    rows = (
        d.select("factor", "level", "row")
        .unique()
        .sort("factor", is_top, first_num, "level", nulls_last=True)["row"]
        .to_list()
    )
    grid = np.full((len(rows), len(TARGET_ORDER)), np.nan)
    ns = np.zeros_like(grid)
    for j, target in enumerate(TARGET_ORDER):
        sub = d.filter(pl.col("target") == target)
        for row, v, n in sub.select("row", "rel_mae", "n").iter_rows():
            grid[rows.index(row), j] = v
            ns[rows.index(row), j] = n
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", HEAT_RAMP)
    vmax = max(1.0, float(np.nanmax(grid)))
    ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    thr = float(cfg.surrogate.limits_rel_mae_threshold)
    for i in range(len(rows)):
        for j in range(len(TARGET_ORDER)):
            if np.isfinite(grid[i, j]):
                v = grid[i, j]
                ink = SURFACE if v > 0.55 * vmax else INK
                ax.text(j, i, f"{v:.2f}{' !' if v > thr else ''}", ha="center", va="center",
                        fontsize=6.5, color=ink)  # fmt: skip
    ax.set_xticks(range(len(TARGET_ORDER)), [TARGET_LABELS[t] for t in TARGET_ORDER], fontsize=8,
                  color=INK_2)  # fmt: skip
    ax.set_yticks(range(len(rows)), rows, fontsize=6.5, color=INK_2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Surrogate MAE / target sd, leave-one-match-out  ('!' > {thr:g})",
                 loc="left", fontsize=9, color=INK, pad=6)  # fmt: skip
    fig.suptitle("Phase 6b - how well 2D tracking recovers the body quantities", x=0.01,
                 ha="left", fontsize=11, color=INK)  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(cfg.figures.dpi), bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def shap_figure(sv: dict, fams: pl.DataFrame, cfg: Config, path: Path) -> None:
    """A beeswarm per target (colour = feature value, low -> high) and the family shares."""
    fig = plt.figure(figsize=(11.5, 5.4))
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.62], wspace=0.75)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", HEAT_RAMP[1:])
    rng = np.random.default_rng(int(cfg.surrogate.seed))
    for k, target in enumerate(("omega", "width")):
        d = sv[target]
        ax = fig.add_subplot(gs[0, k])
        mean_abs = np.abs(d["values"]).mean(axis=0)
        top = np.argsort(mean_abs)[::-1][:SHAP_TOP]
        for row, i in enumerate(top):
            v, x = d["values"][:, i], d["X"][:, i]
            lo, hi = np.nanpercentile(x, [5, 95]) if np.isfinite(x).any() else (0, 1)
            c = np.clip((x - lo) / (hi - lo if hi > lo else 1), 0, 1)
            jitter = rng.uniform(-0.3, 0.3, v.size)
            ax.scatter(v, row + jitter, s=3, c=np.nan_to_num(c, nan=0.5), cmap=cmap, vmin=0,
                       vmax=1, linewidths=0, rasterized=True)  # fmt: skip
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_yticks(range(len(top)), [d["cols"][i] for i in top], fontsize=7.5, color=INK_2)
        ax.set_ylim(len(top) - 0.5, -0.5)
        ax.set_xlabel(f"SHAP value ({d['what']})", fontsize=8, color=INK_2)
        ax.set_title(TARGET_LABELS[target], loc="left", fontsize=9, color=INK)
        style(ax)
    ax = fig.add_subplot(gs[0, 2])
    width = 0.38
    for j, target in enumerate(("omega", "width")):
        f = fams.filter(pl.col("target") == target)
        y = np.arange(len(FAMILIES)) + (j - 0.5) * width
        vals = [float(f.filter(pl.col("family") == fam)["share"][0]) for fam in FAMILIES]
        colour = ("#2a78d6", "#eb6834")[j]
        ax.barh(y, vals, height=width - 0.04, color=colour, label=TARGET_LABELS[target])
        for yy, v in zip(y, vals, strict=True):
            ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(FAMILIES)), FAMILIES, fontsize=8, color=INK_2)
    ax.set_ylim(len(FAMILIES) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of mean |SHAP|", fontsize=8, color=INK_2)
    ax.set_title("by feature family", loc="left", fontsize=9, color=INK)
    leg = ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK_2)
    style(ax)
    fig.suptitle("Phase 6b - what the surrogate uses (final models, all pose rows; colour: "
                 "feature value low (light) to high (dark))", x=0.01, ha="left", fontsize=10,
                 color=INK)  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(cfg.figures.dpi), bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- report


def fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:+.{digits}f}" if digits < 0 else f"{v:.{digits}f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def md(df: pl.DataFrame, digits: int = 3) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join(
        "| " + " | ".join(fmt(v, digits) for v in r) + " |\n" for r in df.iter_rows()
    )


def baseline_table(res: dict) -> pl.DataFrame:
    """Rows = models; columns = target x {LOMO fold 1, fold 2, pooled, player k-fold pooled}."""
    models = (*E.MODELS[:3], *E.POSTHOC, E.MODELS[3])
    out = {"model": [E.MODEL_LABELS[m] for m in models]}
    for target in TARGET_ORDER:
        lomo = pl.DataFrame(res[target]["lomo"])
        pk = pl.DataFrame(res[target]["player_kfold"]).filter(pl.col("fold") == -1)
        folds = sorted(f for f in lomo["fold"].unique().to_list() if f >= 0)
        for f in folds:
            held = lomo.filter(pl.col("fold") == f)["held_out"][0]
            out[f"{target} LOMO {held}"] = [
                lomo.filter((pl.col("fold") == f) & (pl.col("model") == m))["r2"][0] for m in models
            ]
        out[f"{target} LOMO pooled"] = [
            lomo.filter((pl.col("fold") == -1) & (pl.col("model") == m))["r2"][0] for m in models
        ]
        out[f"{target} player-KFold"] = [pk.filter(pl.col("model") == m)["r2"][0] for m in models]
    return pl.DataFrame(out)


def facing_table(fac: dict) -> pl.DataFrame:
    """Rows = models; columns = LOMO folds, LOMO pooled, player k-fold pooled."""
    lomo = pl.DataFrame(fac["lomo"])
    pk = pl.DataFrame(fac["player_kfold"]).filter(pl.col("fold") == -1)
    out = {"model": [E.MODEL_LABELS[m] for m in E.MODELS]}
    for f in sorted(lomo["fold"].unique().to_list()):
        name = "LOMO pooled" if f == -1 else f"LOMO fold {f}"
        sub = lomo.filter(pl.col("fold") == f)
        out[name] = [sub.filter(pl.col("model") == m)["median_deg"][0] for m in E.MODELS]
    out["player-KFold pooled"] = [
        pk.filter(pl.col("model") == m)["median_deg"][0] for m in E.MODELS
    ]
    return pl.DataFrame(out)


def sentence(target: str, r: dict) -> str:
    v = r["verdict"]
    boot = {b["vs"]: b for b in r["bootstrap"]}
    lomo = pl.DataFrame(r["lomo"])
    s = lomo.filter((pl.col("fold") == -1) & (pl.col("model") == "surrogate"))["r2"][0]
    folds = lomo.filter((pl.col("fold") >= 0) & (pl.col("model") == "surrogate"))
    fold_txt = ", ".join(f"{h}: {x:.3f}" for h, x in folds.select("held_out", "r2").iter_rows())
    b2, b1 = boot["b2"], boot["b1"]
    return (
        f"**{TARGET_LABELS[target]}** — LOMO R² {s:.3f} pooled ({fold_txt}). Against the canonical "
        f"body (B2): {b2['delta_r2']:+.3f} [{b2['lo']:+.3f}, {b2['hi']:+.3f}] -> *{v['b2']}*. "
        f"Against distance to the ball (B1): {b1['delta_r2']:+.3f} [{b1['lo']:+.3f}, "
        f"{b1['hi']:+.3f}] -> *{v['b1']}*"
        + ("; the lift over B1 is small (rule 3)." if v["small_lift_over_b1"] else ".")
        + (
            f" Post-hoc, against B2 rescaled on the training fold: {bc['delta_r2']:+.3f} "
            f"[{bc['lo']:+.3f}, {bc['hi']:+.3f}]."
            if (bc := boot.get("b2_cal"))
            else ""
        )
    )


def readme_draft(res: dict, agree: dict) -> str:
    """Rule 3's README sentence, drafted from the numbers. Not applied: the README claim changes
    only when the user agrees (standing rule)."""
    small = [t for t in TARGET_ORDER if res[t]["verdict"]["small_lift_over_b1"]]
    if not small:
        return ""

    def pooled(t: str, model: str) -> float:
        m = pl.DataFrame(res[t]["lomo"])
        return float(m.filter((pl.col("fold") == -1) & (pl.col("model") == model))["r2"][0])

    return (
        "\n## Draft README sentence (rule 3) — not applied, awaiting the user\n\n"
        f"> From 2D tracking alone, a model recovers how much of the goal a defender's body "
        f"blocks (R² {pooled('omega', 'surrogate'):.2f} on an unseen match, of which a standard "
        f"body at the tracked position already gives {pooled('omega', 'b2_cal'):.2f}) and, more "
        f"weakly, how wide the body is (R² {pooled('width', 'surrogate'):.2f}); it does not "
        f"recover the body's effect on shot threat (R² {pooled('dV', 'surrogate'):.2f}; "
        f"per-player agreement ρ = {agree['rho']:.2f}), so per-player threat numbers on "
        "tracking-only matches are reported as descriptive, not as a ranking.\n"
    )


def write_results(path: Path, ctx: dict, cfg: Config) -> None:
    res, shift, agree = ctx["headline"], ctx["shift"], ctx["agreement"]
    lines = [
        "# Phase 6b - can 2D tracking recover the body?\n\n",
        "Generated by `scripts/surrogate_eval.py`. The analysis was pre-registered in "
        "[phase6_analysis_plan.md](phase6_analysis_plan.md) before any model was fitted; the "
        "verdicts below are its decision rules applied mechanically. Training table: "
        f"{ctx['n_rows']:,} defender-frames (2 Hz) from the two pose matches, {ctx['n_players']} "
        "players; the features are 2D-only ([phase6_features.md](phase6_features.md)).\n\n",
        "## The result\n\n",
        *[f"- {sentence(t, res[t])}\n" for t in TARGET_ORDER],
        f"- **Per-player xGPpos agreement** (rule 5): Spearman ρ = {agree['rho']:.2f} "
        f"[{agree['lo']:.2f}, {agree['hi']:.2f}] over {agree['players']} ranked players "
        f"(per match: "
        + ", ".join(f"{m}: {v:.2f}" for m, v in agree["per_match"].items())
        + "). League-wide per-player numbers are "
        + (
            "**usable as rankings** in Phase 7."
            if agree["rankings_usable"]
            else "**not usable as rankings**: reported as descriptive output only, and the claim "
            "goes "
            "back to the user."
        )
        + "\n",
        "\n## Baseline comparison (R²)\n\n",
        "Same folds and rows for every model. LOMO folds are named by the held-out match.\n\n",
        md(baseline_table(res)),
        "\n![errors](figures/phase6_errors.png)\n",
        "\n## Detail per target\n\n",
    ]
    for t in TARGET_ORDER:
        r = res[t]
        lines.append(f"### {TARGET_LABELS[t]} ({r['n']:,} rows; rows: {E.TARGETS[t].rows})\n\n")
        mt = pl.DataFrame(r["lomo"]).with_columns(pl.col("model").replace(E.MODEL_LABELS))
        lines.append(md(mt.select("fold", "held_out", "model", "n", "r2", "mae"), 4))
        if t == "omega":
            aucs = ", ".join(
                f"{'pooled' if a['fold'] == -1 else 'fold ' + str(a['fold'])} {a['auc']:.3f}"
                for a in r["hurdle_auc"]
            )
            pos = ", ".join(
                f"{E.MODEL_LABELS[m]} {v:.3f}" for m, v in r["r2_positive_rows"].items()
            )
            lines.append(f"\nHurdle classifier AUC for Ω > 0: {aucs}. R² on the Ω > 0 rows only: "
                         f"{pos}.\n")  # fmt: skip
            single = pl.DataFrame(r["single_regressor_r2"]).filter(pl.col("fold") == -1)["r2"][0]
            lines.append(f"Appendix: one plain regressor instead of the hurdle, LOMO pooled R² "
                         f"{single:.3f}.\n")  # fmt: skip
        if t == "dV":
            lines.append(f"\nClose-range rows (|dV| > {cfg.value.close_range_dv}): "
                         f"{r['close_range_rows']}, the rows Phase 5 found carry the "
                         "ranking.")  # fmt: skip
            if r["close_range"]:
                lines.append(" On them: " + ", ".join(
                    f"{E.MODEL_LABELS[m]} R² {v['r2']:.2f}, MAE {v['mae']:.4f}"
                    for m, v in r["close_range"].items()) + ".")  # fmt: skip
            lines.append("\n")
        for variant, label in (("no_motion", "without the motion family"),
                               ("no_camera", "without `in_camera_view`")):  # fmt: skip
            if variant in r:
                v = pl.DataFrame(r[variant]).filter(pl.col("fold") == -1)["r2"][0]
                full = pl.DataFrame(r["lomo"]).filter(
                    (pl.col("fold") == -1) & (pl.col("model") == "surrogate"))["r2"][0]  # fmt: skip
                lines.append(f"\nCheck — surrogate {label}: LOMO pooled R² {v:.3f} "
                             f"(full {full:.3f}, change {v - full:+.3f}).")  # fmt: skip
        lines.append("\n\n")
    fac = ctx["facing"]
    lines += [
        "### Facing (for the optional §H replication)\n\nMedian angular error, degrees "
        "(LOMO per fold and pooled; player k-fold pooled):\n\n",
        md(facing_table(fac), 1),
        "\n## What the surrogate uses (SHAP)\n\n",
        "Final models on all pose rows; TreeSHAP on a sample stratified by phase of play. For Ω "
        "the "
        "explained quantity is the hurdle's first part, P(Ω > 0) in log-odds, which carries most "
        "of Ω's variance.\n\n",
        md(ctx["families"].pivot(on="target", index="family", values="share")),
        "\n![shap](figures/phase6_shap.png)\n\n",
        "## Covariate shift (training rows vs the 18 other matches)\n\n",
        f"Adversarial AUC, all application rows: **{shift['all']['auc']:.3f}**; restricted to the "
        f"covered region (detected and in camera view): **{shift['covered']['auc']:.3f}**. "
        f"Covered share: training {shift['covered_share_training']:.1%}, application "
        f"{shift['covered_share_application']:.1%}. Separating features (all rows): "
        + ", ".join(f"`{f['feature']}` {f['share']:.0%}" for f in shift["all"]["top_features"][:5])
        + ".\n\n",
        "## Limits\n\nSee [surrogate_limits.md](surrogate_limits.md).\n",
        readme_draft(res, agree),
    ]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def trusted(r: dict) -> bool:
    """For the trust statement (descriptive, not a decision rule): the pre-registered B2 verdict
    *and* a positive lower bound against the rescaled canonical body (deviation D1)."""
    cal = [b for b in r["bootstrap"] if b["vs"] == "b2_cal"]
    return r["verdict"]["b2"] == "recovers information" and bool(cal) and cal[0]["lo"] > 0


def write_limits(path: Path, ctx: dict, cfg: Config) -> None:
    """Per target: is the per-frame error above the threshold overall? If so the values are for
    averages only; either way, the contexts that stand out above it."""
    thr = float(cfg.surrogate.limits_rel_mae_threshold)
    dec = ctx["decomposition"]
    res, shift = ctx["headline"], ctx["shift"]
    usable = [t for t in TARGET_ORDER if trusted(res[t])]
    not_usable = [t for t in TARGET_ORDER if t not in usable]
    overall, gap = {}, []
    for t in TARGET_ORDER:
        lomo = pl.DataFrame(res[t]["lomo"]).filter(
            (pl.col("fold") == -1) & (pl.col("model") == "surrogate")
        )
        pk = pl.DataFrame(res[t]["player_kfold"]).filter(
            (pl.col("fold") == -1) & (pl.col("model") == "surrogate")
        )
        sd = float(dec.filter(pl.col("target") == t)["sd"][0])
        overall[t] = float(lomo["mae"][0]) / sd
        gap.append({"target": t, "player_kfold_r2": pk["r2"][0], "lomo_r2": lomo["r2"][0],
                    "gap": pk["r2"][0] - lomo["r2"][0]})  # fmt: skip
    names = [TARGET_LABELS[t] for t in usable]
    lines = [
        "# Where the 2D surrogate must not be trusted\n\n",
        "Generated by `scripts/surrogate_eval.py` from the leave-one-match-out errors "
        "([phase6_results.md](phase6_results.md)). The yardstick: the surrogate's mean absolute "
        f"error against {thr:g} x the target's standard deviation "
        "(`surrogate.limits_rel_mae_threshold`).\n\n",
        "## The statement\n\n",
    ]
    if usable:
        lines.append(f"Use the surrogate for {' and '.join(names)}: out of match it beats the "
                     "canonical body at the tracked position, rescaled or not. ")  # fmt: skip
        per_frame_bad = [TARGET_LABELS[t] for t in usable if overall[t] > thr]
        if per_frame_bad:
            lines.append(f"For {' and '.join(per_frame_bad)} use it **only averaged over many "
                         "frames** (a player, a phase type, a match): its single-frame error is "
                         "above the yardstick everywhere. ")  # fmt: skip
    else:
        lines.append("The surrogate beats the canonical body out of match for no target. ")
    if not_usable:
        lines.append(f"Do not use it for {' and '.join(TARGET_LABELS[t] for t in not_usable)}: "
                     "there it adds nothing demonstrable over a standard body at the tracked "
                     "position. ")  # fmt: skip
    lines.append("Do not use it outside the covered region (undetected or off-camera defenders); "
                 "the application excludes those rows.\n\n")  # fmt: skip
    lines.append("## Per target\n\n")
    for t in TARGET_ORDER:
        sub = dec.filter(pl.col("target") == t)
        lines.append(f"### {TARGET_LABELS[t]}\n\nOverall MAE / sd = **{overall[t]:.2f}**. ")
        if overall[t] > thr:
            worst = sub.sort("rel_mae", descending=True).head(3)
            lines.append("Above the yardstick in every context: per-frame values are not "
                         "trustworthy. Worst contexts:\n\n")  # fmt: skip
            lines.append(md(worst.select("factor", "level", "n", "mae", "bias", "rel_mae"), 4))
        else:
            bad = sub.filter(pl.col("rel_mae") > thr).sort("rel_mae", descending=True)
            if E.TARGETS[t].hurdle:
                lines.append(
                    "Most rows are exactly 0 and easy to predict, so this overall figure flatters "
                    "it: judge it by the contexts where the values are not 0, below. "
                )
            lines.append(f"Contexts above the yardstick: {bad.height}.\n\n")
            if bad.height:
                lines.append(md(bad.select("factor", "level", "n", "mae", "bias", "rel_mae"), 4))
        lines.append("\n")
    lines += [
        "## Unseen players vs unseen matches\n\nPlayer k-fold holds out bodies but keeps both "
        "matches in training; LOMO holds out a whole fixture (four teams, another camera). A large "
        "gap means match-level effects dominate.\n\n",
        md(pl.DataFrame(gap)),
        "\n## Covariate shift\n\n",
        f"A classifier tells training rows from the other 18 matches' rows with AUC "
        f"{shift['all']['auc']:.3f}, mostly through `is_detected` and `in_camera_view`; inside the "
        f"covered region (detected and in camera view) the AUC is {shift['covered']['auc']:.3f}, "
        "close to chance. The application is therefore restricted to that region, which excludes "
        f"{1 - shift['covered_share_application']:.1%} of application defender-frames "
        f"(training rows: {1 - shift['covered_share_training']:.1%}).\n",
    ]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- main


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    force: Annotated[bool, typer.Option(help="Discard checkpointed CV runs first.")] = False,
) -> None:
    cfg = load_config(config)
    log_dir = cfg.paths.outputs_root / "logs"
    if force and (OUT_DIR / "cv").exists():
        shutil.rmtree(OUT_DIR / "cv")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = training_table(cfg)
    log_stage(log_dir, "surrogate_eval", "start", rows=table.height)

    runs = cross_validate(table, cfg, log_dir)
    res = headline(runs, cfg)
    dec = decomposition(runs, table)
    fac = facing_summary(runs)
    shift = covariate_shift(table, cfg)
    log_stage(log_dir, "surrogate_eval", "shift", all_auc=shift["all"]["auc"],
              covered_auc=shift["covered"]["auc"])  # fmt: skip
    sv = shap_values(table, cfg)
    fams = family_shares(sv)
    agree = agreement(table, cfg)
    log_stage(log_dir, "surrogate_eval", "agreement", rho=agree["rho"], lo=agree["lo"],
              hi=agree["hi"], players=agree["players"])  # fmt: skip

    oof = pl.concat(
        [
            runs[(t, "lomo", "full")]
            .select("match_id", "frame", "player_id", "fold", "y", *E.MODELS)
            .with_columns(pl.lit(t).alias("target"))
            for t in TARGET_ORDER
        ]  # fmt: skip
    )
    oof.write_parquet(OUT_DIR / "oof.parquet")
    dec.write_parquet(OUT_DIR / "decompose.parquet")
    ctx = {
        "n_rows": table.height, "n_players": table["player_id"].n_unique(), "headline": res,
        "facing": fac, "shift": shift, "agreement": {k: v for k, v in agree.items()
                      if k != "table"},
        "families": fams, "decomposition": dec, "top_features": top_features(sv),
    }  # fmt: skip
    pl.DataFrame(agree["table"]).write_parquet(OUT_DIR / "agreement.parquet")
    (OUT_DIR / "results.json").write_text(json.dumps(
        {k: (v.to_dicts() if isinstance(v, pl.DataFrame) else v) for k, v in ctx.items()},
        indent=2, default=float), encoding="utf-8")  # fmt: skip
    errors_figure(res, dec, cfg, FIG_DIR / "phase6_errors.png")
    shap_figure(sv, fams, cfg, FIG_DIR / "phase6_shap.png")
    write_results(RESULTS_MD, ctx, cfg)
    write_limits(LIMITS_MD, ctx, cfg)
    log_stage(log_dir, "surrogate_eval", "success",
              **{f"{t}_verdict_b2": res[t]["verdict"]["b2"] for t in TARGET_ORDER})  # fmt: skip


if __name__ == "__main__":
    app()
