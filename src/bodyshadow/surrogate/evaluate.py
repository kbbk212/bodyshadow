"""Cross-validation, baselines, metrics and error decomposition for the surrogate (phase 6b).

The pre-registration is `docs/phase6_analysis_plan.md`; this module is its machinery. Two rules
are structural rather than conventions:

- **Only grouped schemes exist.** `PROTOCOLS` is leave-one-match-out (the headline) and
  player-grouped k-fold. There is no random split anywhere, so none can be quoted by accident; an
  unknown protocol raises.
- **Baselines share the folds and the rows.** `run_cv` fits the surrogate and every baseline on the
  same training indices and predicts the same held-out rows, so every comparison is paired.

Categorical one-hot levels come from the training fold only (`features.as_matrix(categories=...)`),
so a level first seen in the held-out match is all-zeros there instead of a new column.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.metrics import scoring
from bodyshadow.surrogate.features import FEATURES, as_matrix, feature_names
from bodyshadow.surrogate.model import make_model, xgb_params
from bodyshadow.surrogate.splits import (
    Fold,
    assert_no_leakage,
    grouped_kfold,
    leave_one_group_out,
)

PROTOCOLS = ("lomo", "player_kfold")
MODELS = ("b0", "b1", "b2", "surrogate")
# Post-hoc (analysis plan deviation D1): reported beside the pre-registered models, never used by a
# decision rule. B2 rescaled by a linear fit on the training fold, so a level offset between the
# canonical and the measured body (width: ~0.5 m vs a 0.79 m median) cannot pass for information.
POSTHOC = ("b2_cal",)
MODEL_LABELS = {
    "b0": "B0 mean",
    "b1": "B1 distance to ball",
    "b2": "B2 canonical body",
    "b2_cal": "B2 rescaled (post-hoc)",
    "surrogate": "surrogate",
}
B1_FEATURE = "dist_ball"


@dataclass(frozen=True)
class TargetSpec:
    column: str
    hurdle: bool
    b2: str | None  # feature column that *is* the canonical-body answer; None = 0 by definition
    lo: float | None
    hi: float | None
    rows: str  # human-readable row rule, for the report


TARGETS: dict[str, TargetSpec] = {
    "omega": TargetSpec("omega", True, "canonical_omega", 0.0, 1.0, "all usable rows"),
    "width": TargetSpec(
        "projected_width_m", False, "canonical_width_m", 0.0, None, "width not null"
    ),
    "dV": TargetSpec("dV", True, None, None, None, "shooting zone, dV not null"),
}


def target_rows(table: pl.DataFrame, target: str) -> pl.DataFrame:
    spec = TARGETS[target]
    rows = table.filter(pl.col(spec.column).is_not_null())
    if target == "dV":
        rows = rows.filter(pl.col("in_delta_v"))
    return rows


def make_folds(table: pl.DataFrame, protocol: str, cfg: Config) -> list[Fold]:
    if protocol == "lomo":
        groups = table["match_id"].to_numpy()
        folds = leave_one_group_out(groups)
    elif protocol == "player_kfold":
        groups = table["player_id"].to_numpy()
        sc = cfg.surrogate
        folds = grouped_kfold(groups, int(sc.player_kfold_splits), int(sc.seed))
    else:
        raise ValueError(
            f"protocol must be one of {PROTOCOLS} (no random split exists): {protocol!r}"
        )
    assert_no_leakage(folds, groups)
    return folds


def categories_of(train: pl.DataFrame, names: Sequence[str]) -> dict[str, list[str]]:
    return {
        n: sorted(train[n].drop_nulls().unique().to_list())
        for n in names
        if FEATURES[n].kind == "cat"
    }


def design(
    train: pl.DataFrame, test: pl.DataFrame, names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cats = categories_of(train, names)
    Xtr, cols = as_matrix(train, list(names), cats)
    Xte, _ = as_matrix(test, list(names), cats)
    return Xtr, Xte, cols


def _clip(p: np.ndarray, spec: TargetSpec) -> np.ndarray:
    return np.clip(p, spec.lo, spec.hi).astype(np.float32) if spec.lo is not None else p


def baseline_predictions(
    train: pl.DataFrame, test: pl.DataFrame, target: str, cfg: Config
) -> dict[str, np.ndarray]:
    """B0 training mean, B1 the same estimator on `dist_ball` alone, B2 the canonical body."""
    spec = TARGETS[target]
    y = train[spec.column].to_numpy().astype(np.float32)
    b1 = make_model(spec.hurdle, cfg).fit(*_one_feature(train, y))
    if spec.b2 is None:
        b2 = np.zeros(test.height, np.float32)
        b2_cal = np.full(test.height, float(y.mean()), np.float32)
    else:
        b2 = test[spec.b2].fill_null(0.0).to_numpy().astype(np.float32)
        x_tr = train[spec.b2].fill_null(0.0).to_numpy().astype(np.float64)
        slope, intercept = np.polyfit(x_tr, y.astype(np.float64), 1)
        b2_cal = _clip((intercept + slope * b2).astype(np.float32), spec)
    return {
        "b0": np.full(test.height, float(y.mean()), np.float32),
        "b1": _clip(b1.predict(_one_feature(test)[0]), spec),
        "b2": b2,
        "b2_cal": b2_cal,
    }


def _one_feature(df: pl.DataFrame, y: np.ndarray | None = None):
    X = df[B1_FEATURE].cast(pl.Float32).to_numpy().reshape(-1, 1)
    return (X, y) if y is not None else (X,)


def run_cv(
    table: pl.DataFrame,
    target: str,
    protocol: str,
    cfg: Config,
    names: Sequence[str] | None = None,
    baselines: bool = True,
) -> pl.DataFrame:
    """Out-of-fold predictions of the surrogate (and baselines) for every row of the target.

    Columns: `match_id, frame, player_id, possession_id, fold, y, surrogate[, b0, b1, b2]`, plus
    `p_nonzero` for hurdle targets and `single` (one plain regressor) for Ω.
    """
    spec = TARGETS[target]
    names = list(FEATURES) if names is None else list(names)
    rows = target_rows(table, target)
    folds = make_folds(rows, protocol, cfg)
    y = rows[spec.column].to_numpy().astype(np.float32)
    out = {
        k: np.full(rows.height, np.nan, np.float32) for k in ("surrogate", "p_nonzero", "single")
    }
    if baselines:
        out |= {k: np.full(rows.height, np.nan, np.float32) for k in (*MODELS[:3], *POSTHOC)}
    fold_of = np.full(rows.height, -1, np.int32)
    for i, (tr, te) in enumerate(folds):
        train, test = rows[tr], rows[te]
        Xtr, Xte, _ = design(train, test, names)
        model = make_model(spec.hurdle, cfg).fit(Xtr, y[tr])
        out["surrogate"][te] = _clip(model.predict(Xte), spec)
        if hasattr(model, "predict_nonzero"):
            out["p_nonzero"][te] = model.predict_nonzero(Xte)
        if target == "omega":
            single = make_model(False, cfg).fit(Xtr, y[tr])
            out["single"][te] = _clip(single.predict(Xte), spec)
        if baselines:
            for k, v in baseline_predictions(train, test, target, cfg).items():
                out[k][te] = v
        fold_of[te] = i
    keep = [k for k, v in out.items() if not np.isnan(v).all()]
    return rows.select("match_id", "frame", "player_id", "possession_id").with_columns(
        pl.Series("fold", fold_of),
        pl.Series("y", y),
        *[pl.Series(k, out[k]) for k in keep],
    )


# --- facing (6b step 3b; only for the optional replication) ---


def angle_error_deg(cos_t, sin_t, cos_p, sin_p) -> np.ndarray:
    return np.degrees(
        np.abs(np.arctan2(sin_t * cos_p - cos_t * sin_p, cos_t * cos_p + sin_t * sin_p))
    )


def _unit(c: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.hypot(c, s)
    n = np.where(n > 0, n, 1.0)
    return c / n, s / n


def run_facing_cv(table: pl.DataFrame, protocol: str, cfg: Config) -> pl.DataFrame:
    """Out-of-fold facing (unit vector relative to the ball direction) and angular errors."""
    rows = table.filter(
        pl.col("facing_rel_cos").is_not_null() & pl.col("facing_rel_sin").is_not_null()
    )
    folds = make_folds(rows, protocol, cfg)
    yc = rows["facing_rel_cos"].to_numpy().astype(np.float32)
    ys = rows["facing_rel_sin"].to_numpy().astype(np.float32)
    pred = {k: np.zeros((rows.height, 2), np.float32) for k in MODELS}
    names = list(FEATURES)
    for tr, te in folds:
        train, test = rows[tr], rows[te]
        Xtr, Xte, _ = design(train, test, names)
        for j, yy in enumerate((yc, ys)):
            pred["surrogate"][te, j] = make_model(False, cfg).fit(Xtr, yy[tr]).predict(Xte)
            pred["b1"][te, j] = (
                make_model(False, cfg)
                .fit(*_one_feature(train, yy[tr]))
                .predict(_one_feature(test)[0])
            )
            pred["b0"][te, j] = yy[tr].mean()
        pred["b2"][te] = (1.0, 0.0)  # facing the ball
    fold_of = np.zeros(rows.height, np.int32)
    for i, (_, te) in enumerate(folds):
        fold_of[te] = i
    cols = [pl.Series("fold", fold_of)]
    for k, p in pred.items():
        c, s = _unit(p[:, 0], p[:, 1])
        cols.append(pl.Series(f"err_{k}", angle_error_deg(yc, ys, c, s).astype(np.float32)))
    return rows.select("match_id", "frame", "player_id", "possession_id").with_columns(cols)


# --- metrics ---


def r2(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / sst if sst > 0 else float("nan")


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, np.float64) - np.asarray(p, np.float64))))


def metric_table(oof: pl.DataFrame, models: Sequence[str] = (*MODELS, *POSTHOC)) -> pl.DataFrame:
    """R² and MAE per model, per fold (`fold` 0..k-1, labelled by its held-out match when LOMO)
    and pooled (`fold = -1`)."""
    rows = []
    groups = [(-1, oof)] + [(int(f), g) for (f,), g in oof.group_by("fold", maintain_order=True)]
    for f, g in sorted(groups, key=lambda t: t[0]):
        held = g["match_id"].unique().to_list()
        for m in models:
            if m not in g.columns:
                continue
            y, p = g["y"].to_numpy(), g[m].to_numpy()
            rows.append({"fold": f, "held_out": held[0] if len(held) == 1 else None, "model": m,
                         "n": g.height, "r2": r2(y, p), "mae": mae(y, p)})  # fmt: skip
    return pl.DataFrame(rows)


def bootstrap_r2_deltas(
    oof: pl.DataFrame, cfg: Config, bases: Sequence[str] = ("b1", "b2"), model: str = "surrogate"
) -> pl.DataFrame:
    """`model` − each base in R² on the pooled out-of-fold rows, possession-cluster bootstrap
    stratified by match (the Phase 4b scheme: each match contributes as many possessions as it has).

    R² needs only per-cluster sums (n, Σy, Σy², and each model's Σ(y − p)²), so a replicate is a
    weighted sum over clusters: no resampled row arrays are ever held (92k rows x 1000 replicates
    would be ~0.7 GB). The point estimate is on the observed rows.
    """
    sc = cfg.surrogate
    cols = [model, *bases]
    sums = (
        oof.group_by("match_id", "possession_id")
        .agg(
            pl.len().alias("n"),
            pl.col("y").cast(pl.Float64).sum().alias("sy"),
            (pl.col("y").cast(pl.Float64) ** 2).sum().alias("syy"),
            *[
                ((pl.col("y") - pl.col(c)).cast(pl.Float64) ** 2).sum().alias(f"e_{c}")
                for c in cols
            ],
        )
        .sort("match_id", "possession_id")
    )
    strata = sums["match_id"].to_numpy()
    rng = np.random.default_rng(int(sc.seed))
    blocks = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    reps = int(sc.bootstrap_reps)
    w = np.zeros((reps, sums.height), np.float64)
    for r in range(reps):
        for b in blocks:
            np.add.at(w[r], rng.choice(b, size=b.size, replace=True), 1.0)
    n, sy, syy = (w @ sums[c].to_numpy() for c in ("n", "sy", "syy"))
    sst = syy - sy**2 / n
    boot_r2 = {c: 1.0 - (w @ sums[f"e_{c}"].to_numpy()) / sst for c in cols}
    y = oof["y"].to_numpy()
    rows = []
    for base in bases:
        point = r2(y, oof[model].to_numpy()) - r2(y, oof[base].to_numpy())
        d = boot_r2[model] - boot_r2[base]
        lo, hi = np.percentile(d[np.isfinite(d)], [2.5, 97.5])
        rows.append({"vs": base, "delta_r2": point, "lo": float(lo), "hi": float(hi)})
    return pl.DataFrame(rows)


def fold_deltas(oof: pl.DataFrame) -> pl.DataFrame:
    """Per-fold surrogate − baseline R² (the decision rule needs both LOMO folds)."""
    m = metric_table(oof).filter(pl.col("fold") >= 0)
    wide = m.pivot(on="model", index=["fold", "held_out"], values="r2")
    return wide.select(
        "fold", "held_out",
        (pl.col("surrogate") - pl.col("b1")).alias("vs_b1"),
        (pl.col("surrogate") - pl.col("b2")).alias("vs_b2"),
    )  # fmt: skip


# --- error decomposition and covariate shift ---

DIST_BINS = (2.0, 5.0, 10.0, 20.0)
SPEED_BINS = (1.0, 3.0, 5.0)


def _binned(col: str, edges: Sequence[float], unit: str) -> pl.Expr:
    labels = [f"< {edges[0]:g} {unit}"]
    labels += [f"{a:g}-{b:g} {unit}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    labels += [f">= {edges[-1]:g} {unit}"]
    return pl.col(col).cut(list(edges), labels=labels, left_closed=True).cast(pl.String)


DECOMPOSE_BY = {
    "phase_of_play": pl.col("phase_of_play"),
    "ball in box": (pl.col("ball_zone") == "box").cast(pl.String),
    "distance to ball": _binned("dist_ball", DIST_BINS, "m"),
    "speed": _binned("speed", SPEED_BINS, "m/s"),
    "heading_valid": pl.col("heading_valid").cast(pl.String),
    "is_detected": pl.col("is_detected").cast(pl.String),
    "in_camera_view": pl.col("in_camera_view").cast(pl.String),
    "held-out match": pl.col("match_id").cast(pl.String),
}


def decompose_errors(oof: pl.DataFrame, table: pl.DataFrame, sd: float) -> pl.DataFrame:
    """Surrogate residuals by context: n, MAE, bias, R², and MAE relative to the target's sd."""
    keys = ["match_id", "frame", "player_id"]
    ctx = table.select(*keys, *[e.alias(f"__{k}") for k, e in DECOMPOSE_BY.items()])
    j = oof.join(ctx, on=keys, how="left")
    rows = []
    for name in DECOMPOSE_BY:
        for (level,), g in j.group_by(f"__{name}", maintain_order=True):
            y, p = g["y"].to_numpy(), g["surrogate"].to_numpy()
            err = mae(y, p)
            rows.append({"factor": name, "level": "null" if level is None else str(level),
                         "n": g.height, "mae": err, "bias": float(np.mean(p - y)), "r2": r2(y, p),
                         "rel_mae": err / sd if sd > 0 else float("nan")})  # fmt: skip
    return pl.DataFrame(rows).sort("factor", "level")


def shift_folds(both: pl.DataFrame, cfg: Config) -> list[Fold]:
    """Match-grouped folds, one per pose match: fold i holds pose match i and a share of the
    application matches (`grouped_kfold`). Every fold has both classes on both sides, so every
    model sees the same class balance and the pooled out-of-fold scores are comparable
    (deviation D2: folds of application matches only were scored by models trained on more
    positives, which pulls the pooled AUC below 0.5)."""
    mids = both["match_id"].to_numpy()
    pose = sorted(set(both.filter(pl.col("__train") == 1)["match_id"].to_list()))
    if len(pose) < 2:
        raise ValueError("the covariate-shift check needs at least two training matches")
    k = len(pose)
    apply_ids = np.array(sorted(set(mids.tolist()) - set(pose)))
    fold_of_match = {int(m): i for i, m in enumerate(pose)}
    order = grouped_kfold(apply_ids, k, int(cfg.surrogate.seed))
    for i, (_, te) in enumerate(order):
        fold_of_match |= {int(m): i for m in apply_ids[te]}
    fold = np.array([fold_of_match[int(m)] for m in mids])
    idx = np.arange(mids.size)
    folds = [(idx[fold != i], idx[fold == i]) for i in range(k)]
    assert_no_leakage(folds, mids)
    return folds


def adversarial_auc(
    train_feats: pl.DataFrame, apply_feats: pl.DataFrame, cfg: Config
) -> tuple[float, pl.DataFrame]:
    """Can a classifier tell training rows from application rows? Out-of-fold AUC (folds grouped
    by match) and the features that separate them (gain importance)."""
    names = feature_names()
    both = pl.concat(
        [
            train_feats.select("match_id", *names).with_columns(pl.lit(1).alias("__train")),
            apply_feats.select("match_id", *names).with_columns(pl.lit(0).alias("__train")),
        ]
    )
    X, cols = as_matrix(both, names, categories_of(both, names))
    lab = both["__train"].to_numpy()
    folds = shift_folds(both, cfg)
    p = np.zeros(lab.size, np.float32)
    from xgboost import XGBClassifier

    params = {k: v for k, v in xgb_params(cfg).items() if k != "min_free_ram_gb"}
    for tr, te in folds:
        if lab[tr].min() == lab[tr].max():
            p[te] = lab[tr].mean()
            continue
        clf = XGBClassifier(objective="binary:logistic", **params).fit(X[tr], lab[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    clf = XGBClassifier(objective="binary:logistic", **params).fit(X, lab)
    gain = clf.get_booster().get_score(importance_type="gain")
    imp = pl.DataFrame(
        {"feature": cols, "gain": [gain.get(f"f{i}", 0.0) for i in range(len(cols))]}
    ).with_columns((pl.col("gain") / pl.col("gain").sum()).alias("share"))
    return scoring.auc(lab, p), imp.sort("gain", descending=True)
