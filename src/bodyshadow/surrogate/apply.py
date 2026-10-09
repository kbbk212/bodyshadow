"""Apply the surrogate to every tracking match (phase 6b step 15).

Final models are fitted once on all pose training rows; prediction runs on `surrogate_features` at
5 Hz (the training rows were thinned to 2 Hz only to decorrelate them). The application is
restricted to the **covered region** — detected, in-camera defenders — because the training rows
come only from there (pose follows the camera; 6b step 11 measures how different the rest is).

dV is predicted only where the tracked ball is in shooting range (`ball_base_value > 0`, the 5a
location term); elsewhere it is 0 by definition, as in Phase 5. Per-90 numbers come from Phase 5's
own `metrics.aggregate.exposure` and `per90`, with `surrogate_pred.usable` (= covered) as the
exposure flag in place of usable pose.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.io.convert import scan
from bodyshadow.metrics import aggregate
from bodyshadow.surrogate.evaluate import TARGETS, categories_of, target_rows
from bodyshadow.surrogate.features import FEATURES, KEY_COLS, as_matrix
from bodyshadow.surrogate.model import make_model

PRED_COLS = {"omega": "omega_hat", "width": "width_hat", "dV": "dV_hat"}
FACING = ("facing_rel_cos", "facing_rel_sin")  # two regressors, renormalised (6b step 3b)
ZERO_TWINS = ("dV_size", "dV_posture", "dOmega_q", "dOmega_sr")  # per90 sums them; not predicted


def covered() -> pl.Expr:
    return pl.col("is_detected").fill_null(False) & pl.col("in_camera_view").fill_null(False)


@dataclass
class FinalModels:
    models: dict  # target -> fitted model
    categories: dict  # target -> training category levels
    n_rows: dict  # target -> training rows


def fit_final(table: pl.DataFrame, cfg: Config) -> FinalModels:
    models, cats, n = {}, {}, {}
    names = list(FEATURES)
    for target, spec in TARGETS.items():
        rows = target_rows(table, target)
        cats[target] = categories_of(rows, names)
        X, _ = as_matrix(rows, names, cats[target])
        y = rows[spec.column].to_numpy().astype(np.float32)
        models[target] = make_model(spec.hurdle, cfg).fit(X, y)
        n[target] = rows.height
    rows = table.filter(pl.col(FACING[0]).is_not_null() & pl.col(FACING[1]).is_not_null())
    cats["facing"] = categories_of(rows, names)
    X, _ = as_matrix(rows, names, cats["facing"])
    models["facing"] = [
        make_model(False, cfg).fit(X, rows[c].to_numpy().astype(np.float32)) for c in FACING
    ]
    n["facing"] = rows.height
    return FinalModels(models, cats, n)


def predict_match(feats: pl.DataFrame, fm: FinalModels) -> pl.DataFrame:
    """One row per defender-frame of `feats`: `usable` (covered), shooting zone, predictions
    (null outside the covered region; dV 0 outside the shooting zone)."""
    names = list(FEATURES)
    flags = feats.select(
        *KEY_COLS,
        covered().alias("usable"),
        (pl.col("ball_base_value") > 0).alias("in_shooting_zone"),
    )
    cov = flags["usable"].to_numpy()
    zone = flags["in_shooting_zone"].to_numpy()
    out = {}
    for target, col in PRED_COLS.items():
        spec = TARGETS[target]
        p = np.full(feats.height, np.nan, np.float32)
        rows = cov & zone if target == "dV" else cov
        if rows.any():
            X, _ = as_matrix(feats.filter(pl.Series(rows)), names, fm.categories[target])
            pred = fm.models[target].predict(X)
            if spec.lo is not None:
                pred = np.clip(pred, spec.lo, spec.hi)
            p[rows] = pred
        if target == "dV":
            p[cov & ~zone] = 0.0
        out[col] = p
    face = np.full(feats.height, np.nan, np.float32)
    if cov.any():
        X, _ = as_matrix(feats.filter(pl.Series(cov)), names, fm.categories["facing"])
        c, s = (m.predict(X).astype(np.float64) for m in fm.models["facing"])
        n = np.hypot(c, s)
        face[cov] = np.where(n > 0, c / np.where(n > 0, n, 1.0), np.nan)
    out["facing_cos_hat"] = face
    return flags.with_columns(pl.Series(c, v).fill_nan(None) for c, v in out.items())


def league_per90(cfg: Config, match_ids: list[int]) -> pl.DataFrame:
    """Per `(match_id, player_id)`: surrogate xGPpos per 90 over covered time, Phase 5's formula."""
    exp = aggregate.exposure(cfg, match_ids, coverage="surrogate_pred")
    # a defender never seen in the covered region has no estimate (0 / 0), not a zero
    exp = exp.filter(pl.col("usable_defensive_s") > 0)
    dv = (
        scan(cfg.paths.derived_root, "surrogate_pred", match_ids)
        .filter(pl.col("usable") & pl.col("in_shooting_zone"))
        .select(
            "match_id",
            "frame",
            "player_id",
            pl.col("dV_hat").alias("dV"),
            *[pl.lit(0.0, pl.Float32).alias(c) for c in ZERO_TWINS],
            pl.lit(False).alias("culled"),
        )  # fmt: skip
    )
    out = aggregate.per90(dv, exp, cfg)
    return out.drop([c for c in out.columns if c.startswith(("xgppos_size", "xgppos_posture",
                                                              "domega"))])  # fmt: skip
