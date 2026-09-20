"""The two pass-completion models and the design matrix they share (phase 4b).

The whole phase rests on one comparison being fair, so the two feature sets differ in exactly one
thing: how wide the defender standing next to the lane is.

- `BASE` — pass-level context plus, per slot, `gap_base` (lane clearance if the defender were a
  point with a constant shadow), `along`, `margin`, `closing`. This is the point-player model every
  published pass model uses, and it is given its **best** constant: `fixed_shadow_width_m` is tuned
  by inner grouped CV on the training folds only (`tune_fixed_width`). A win against a strawman
  constant would mean nothing.
- `BODY` — the same list with `gap_base` replaced by `gap_body` (the measured projected width of
  the body actually there) and orientation added as `cos_phi, sin_phi`.

Both sets go through the same estimator, the same folds, the same preprocessing.

**Padded slots.** A pass with fewer than `k` lane defenders gets sentinel slots at 30 m. There is no
body to measure there, so `gap_body` falls back to `gap_base` and the orientation to zero: a padded
slot cannot make the two models disagree, which is the convention Phase 0 q10 and Phase 4a's
`body_ok` flag already use.
"""

from typing import Literal

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from bodyshadow.config import Config
from bodyshadow.metrics import scoring
from bodyshadow.surrogate.splits import grouped_kfold

LOFTED = "lofted"
MAX_ITER = 2000
INNER_SPLITS = 4  # inner grouped CV for the baseline's constant; outer scheme is 5-fold

PASS_FEATURES: list[str] = [
    "length_m",
    "v_pass_mps",
    "cos_angle_to_goal",
    "sin_angle_to_goal",
    "origin_x_m",
    "origin_y_m",
    "n_def_in_lane",
    "pressure_passer_m",
    "pressure_receiver_m",
]
# `is_lofted` is deliberately NOT a model feature. Pass height is derived from the tracked ball's
# own flight, which for an intercepted pass is partly a picture of the interception; it is needed
# to choose the height band the body is measured in, not to predict the outcome. Keeping it out
# costs a little context and removes a whole class of leak. See the plan's Deviations section.
BASE_SLOT_FEATURES = ("gap_base", "along", "margin", "closing_mps")
BODY_SLOT_FEATURES = ("gap_body", "along", "margin", "closing_mps", "cos_phi", "sin_phi")
SPLINE_PREFIXES = ("gap_base", "gap_body", "margin")


def slot_features(names: tuple[str, ...], k: int) -> list[str]:
    """`('gap_base', 'along')`, k = 2 -> `['gap_base_1', 'along_1', 'gap_base_2', 'along_2']`."""
    return [f"{n}_{j + 1}" for j in range(k) for n in names]


def base_features(cfg: Config) -> list[str]:
    return PASS_FEATURES + slot_features(BASE_SLOT_FEATURES, int(cfg.passblock.defenders_per_pass))


def body_features(cfg: Config) -> list[str]:
    return PASS_FEATURES + slot_features(BODY_SLOT_FEATURES, int(cfg.passblock.defenders_per_pass))


def prepare_table(table: pl.DataFrame, cfg: Config, fixed_width_m: float) -> pl.DataFrame:
    """The modelling table with the derived pass-level columns and `gap_*` at a chosen constant.

    `gap_base` is recomputed here rather than read from Phase 4a so that `tune_fixed_width` can
    sweep the constant without rebuilding features; at the config default the two agree.
    """
    k = int(cfg.passblock.defenders_per_pass)
    half = fixed_width_m / 2.0
    out = table.with_columns(
        pl.col("angle_to_goal").cos().cast(pl.Float32).alias("cos_angle_to_goal"),
        pl.col("angle_to_goal").sin().cast(pl.Float32).alias("sin_angle_to_goal"),
        (pl.col("height_class").cast(pl.String) == LOFTED).cast(pl.Float32).alias("is_lofted"),
        pl.col("n_def_in_lane").cast(pl.Float32),
    )
    for j in range(1, k + 1):
        padded = pl.col(f"padded_{j}").fill_null(True)
        gap_base = (pl.col(f"perp_dist_{j}") - half).cast(pl.Float32)
        out = out.with_columns(
            gap_base.alias(f"gap_base_{j}"),
            pl.when(padded)
            .then(gap_base)
            .otherwise(pl.col(f"perp_dist_{j}") - pl.col(f"width_union_{j}") / 2.0)
            .cast(pl.Float32)
            .alias(f"gap_body_{j}"),
            pl.when(padded)
            .then(0.0)
            .otherwise(pl.col(f"cos_phi_{j}"))
            .cast(pl.Float32)
            .alias(f"cos_phi_{j}"),
            pl.when(padded)
            .then(0.0)
            .otherwise(pl.col(f"sin_phi_{j}"))
            .cast(pl.Float32)
            .alias(f"sin_phi_{j}"),
        )
    return out


def design_matrix(table: pl.DataFrame, features: list[str]) -> np.ndarray:
    """`(n, len(features))` float64 with nulls and NaNs left as NaN for the pipeline's imputer."""
    missing = [f for f in features if f not in table.columns]
    if missing:
        raise KeyError(f"design matrix is missing columns {missing}")
    return table.select(
        [pl.col(f).cast(pl.Float64).fill_null(float("nan")) for f in features]
    ).to_numpy()


def make_model(
    kind: Literal["logistic", "xgboost"], features: list[str], cfg: Config
) -> BaseEstimator:
    """The estimator for one feature set. Hyperparameters come from config, never from the data.

    Logistic: median imputation, then a natural-spline expansion of the gap and margin features
    (the ones with an expected non-linear effect — a defender 4 m away is not twice as harmless as
    one at 2 m) and standardisation of the rest, then L2 logistic regression. XGBoost is the
    robustness estimator: shallow, fixed, and no preprocessing beyond imputation.
    """
    pb = cfg.passblock
    if kind == "xgboost":
        from xgboost import XGBClassifier

        params = dict(pb.xgb_robustness.to_dict())
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "clf",
                    XGBClassifier(
                        **params,
                        random_state=int(pb.seed),
                        n_jobs=1,
                        eval_metric="logloss",
                        tree_method="hist",
                    ),
                ),
            ]
        )
    if kind != "logistic":
        raise ValueError(f"unknown estimator {kind!r}")

    spline_idx = [i for i, f in enumerate(features) if f.startswith(SPLINE_PREFIXES)]
    linear_idx = [i for i in range(len(features)) if i not in set(spline_idx)]
    spline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "spline",
                SplineTransformer(
                    n_knots=int(pb.spline_knots),
                    degree=3,
                    # Quantile knots, not uniform: padded slots sit at the 30 m sentinel, so a
                    # uniform basis over [0.2, 30] would spend every knot on empty space and leave
                    # the metre or two where real defenders stand as a single flat interval.
                    knots="quantile",
                    extrapolation="linear",
                ),
            ),
            ("scale", StandardScaler()),
        ]
    )
    linear = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [("spline", spline, spline_idx), ("linear", linear, linear_idx)],
                    remainder="drop",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=float(pb.logistic_C),  # L2 is sklearn's default penalty
                    max_iter=MAX_ITER,
                    random_state=int(pb.seed),
                ),
            ),
        ]
    )


def fit_predict(
    train: pl.DataFrame,
    test: pl.DataFrame,
    features: list[str],
    kind: str,
    cfg: Config,
) -> np.ndarray:
    """Fit on `train`, return `P(completed)` for `test`. Both frames must already be prepared."""
    model = make_model(kind, features, cfg)
    model.fit(design_matrix(train, features), train["completed"].to_numpy())
    return model.predict_proba(design_matrix(test, features))[:, 1]


def tune_fixed_width(train: pl.DataFrame, grid: list[float], cfg: Config) -> float:
    """The constant shadow width that minimises inner grouped-CV log-loss on `train` alone.

    Called once per outer training fold, on that fold's rows only: the baseline never sees the
    held-out passes, not even through its hyperparameter.
    """
    kind = str(cfg.passblock.estimator)
    groups = train[str(cfg.passblock.cv.headline)].to_numpy()
    n_splits = min(INNER_SPLITS, np.unique(groups).size)
    if n_splits < 2:
        return float(grid[0])
    folds = grouped_kfold(groups, n_splits, int(cfg.passblock.seed))
    best_w, best_loss = float(grid[0]), float("inf")
    for width in grid:
        prepared = prepare_table(train, cfg, float(width))
        features = base_features(cfg)
        y = prepared["completed"].to_numpy()
        p = np.empty(prepared.height, dtype=np.float64)
        for tr, te in folds:
            p[te] = fit_predict(prepared[tr], prepared[te], features, kind, cfg)
        loss = scoring.log_loss(y, p)
        if loss < best_loss:
            best_w, best_loss = float(width), loss
    return best_w
