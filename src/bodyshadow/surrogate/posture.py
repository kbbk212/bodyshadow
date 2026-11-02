"""Body position from tracking, learned on the 3D matches (phase 7l, step 1: the bridge).

Pre-registered in `docs/phase7l_analysis_plan.md` §2. One gradient-boosted regressor per measure of
`pose/posture.py`, on the Phase 6a tracking features, with Phase 6's fixed settings. Training rows
are `surrogate_train` rows near the ball, with `d` toward the ball; evaluation is at the held-out
match's close-range moments, against the measure toward the carrier.

A measure must transfer (G1) and beat a linear baseline on plain movement (G2): an estimate that
only restates speed and direction says nothing about the body. Facing is the positive control (G0).
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.pose.posture import FRESH, body_measures
from bodyshadow.shadow.payoff import ols
from bodyshadow.surrogate import evaluate as E
from bodyshadow.surrogate.model import make_model

MOTION = ("speed", "accel_long", "accel_lat", "heading_ball_cos", "heading_ball_sin")
CONTROL = "p7"


def training_rows(
    train: pl.DataFrame, wide: pl.DataFrame, leg: pl.DataFrame, face: pl.DataFrame
) -> pl.DataFrame:
    """`surrogate_train` rows plus `p1..p7`, with `d` toward the ball (same normalised frame)."""
    rows = (
        train.join(wide, on=["frame", "player_id"], how="inner")
        .join(leg, on="player_id", how="left")
        .join(face, on=["frame", "player_id"], how="left")
        .with_columns(pl.col("ball_x_m").alias("tx"), pl.col("ball_y_m").alias("ty"))
    )
    return body_measures(rows)


def motion_matrix(df: pl.DataFrame) -> np.ndarray:
    """Intercept, movement inputs (null = 0) and `heading_valid`."""
    cols = [np.ones(df.height)]
    cols += [df[c].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).to_numpy() for c in MOTION]
    cols.append(df["heading_valid"].cast(pl.Float64).fill_null(0.0).to_numpy())
    return np.column_stack(cols)


def motion_baseline(train: pl.DataFrame, test: pl.DataFrame, target: str) -> np.ndarray:
    """Predictions of the linear movement-only baseline, fitted on `train`."""
    X = motion_matrix(train)
    return motion_matrix(test) @ ols(X, train[target].cast(pl.Float64).to_numpy())


@dataclass(frozen=True)
class FoldResult:
    r2: float
    r2_baseline: float
    r2_near: float
    gamma: float
    n_train: int
    n_test: int


def _gamma(y: np.ndarray, p: np.ndarray) -> float:
    v = float(np.var(p, ddof=1))
    return float(np.cov(p, y)[0, 1] / v) if v > 0 else float("nan")


def bridge_fold(
    train: pl.DataFrame,
    moments: pl.DataFrame,
    near: pl.DataFrame,
    target: str,
    names: list[str],
    cfg: Config,
) -> tuple[FoldResult, pl.DataFrame]:
    """Fit on `train`; score the held-out match's `moments` (carrier) and `near` rows (ball).

    `train`, `moments` and `near` carry `target` and `names`; the caller splits them by match.
    Returns the result and `player_id, y, p` at the moments.
    """
    tr = train.drop_nulls(target)
    te = moments.drop_nulls(target)
    Xtr, Xte, _ = E.design(tr, te, names)
    model = make_model(False, cfg).fit(Xtr, tr[target].to_numpy().astype(np.float32))
    p = np.asarray(model.predict(Xte), dtype=np.float64)
    y = te[target].to_numpy().astype(np.float64)
    base = motion_baseline(tr, te, target)
    nr = near.drop_nulls(target)
    _, Xn, _ = E.design(tr, nr, names)
    pn = np.asarray(model.predict(Xn), dtype=np.float64)
    res = FoldResult(
        r2=float(E.r2(y, p)),
        r2_baseline=float(E.r2(y, base)),
        r2_near=float(E.r2(nr[target].to_numpy().astype(np.float64), pn)),
        gamma=_gamma(y, p),
        n_train=tr.height,
        n_test=te.height,
    )
    out = te.select("player_id").with_columns(pl.Series("y", y), pl.Series("p", p))
    return res, out


def gates(folds: dict[str, list[dict]], cfg: Config) -> dict:
    """G0, G1, G2 per measure from the per-fold results; the labels of the plan's §2."""
    t = cfg.posture.transfer
    out: dict[str, dict] = {}
    for m, fs in folds.items():
        g1 = all(f["r2"] >= float(t["min_r2"]) for f in fs)
        g2 = all(f["r2"] - f["r2_baseline"] >= float(t["min_gain_r2"]) for f in fs)
        label = (
            "transfers" if g1 and g2 else ("movement in disguise" if g1 else "does not transfer")
        )
        out[m] = {"g1": g1, "g2": g2, "label": label}
    control_ok = out[CONTROL]["g1"] if CONTROL in out else False
    continuing = [m for m in FRESH if m in out and out[m]["g1"] and out[m]["g2"]]
    return {"measures": out, "g0": bool(control_ok), "continuing": continuing,
            "stop": not continuing}  # fmt: skip
