"""The danger surface: where shots come from (phase 7i, `docs/phase7i_analysis_plan.md` §1).

Logistic regression of "the attacking team shoots within the window, same possession" on ball location
only: restricted cubic splines of attack-normalised x and |y|, and their products. One fit per held-out
match, so no match scores itself. No players and no provider danger field enter.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from bodyshadow.shadow.payoff import _logit, rcs_basis, rcs_knots

CM_PER_M = 100.0
DF_X, DF_Y = 5, 3


def thinned(frames: pl.Expr, hz: int) -> pl.Expr:
    """Frames of the 10 fps clock kept at `hz` on the 5 Hz grid: 2 Hz = 0.0 and 0.4 s of each second."""
    if hz == 1:
        return frames % 10 == 0
    if hz == 2:
        return (frames % 10 == 0) | (frames % 10 == 4)
    if hz == 5:
        return frames % 2 == 0
    raise ValueError(f"unsupported hz {hz}")


def shot_targets(labels: pl.DataFrame, shots: pl.DataFrame, window_frames: int) -> pl.DataFrame:
    """Labelled rows of one match plus `shot`: same possession, in `(frame, frame + window]`.

    `labels`: `frame, possession_id, attacking_team_id, ball_x_cm, ball_y_cm`. `shots`: `frame,
    possession_id` (the shot's own possession). Rows without a label or a ball are dropped.
    """
    rows = labels.filter(
        pl.col("attacking_team_id").is_not_null() & pl.col("ball_x_cm").is_not_null() & pl.col("ball_y_cm").is_not_null()
    ).sort("frame")  # fmt: skip
    s = shots.select(
        pl.col("frame").cast(pl.Int32).alias("shot_frame"), pl.col("possession_id").cast(pl.Int32)
    ).sort("shot_frame")
    j = rows.with_columns((pl.col("frame") + 1).cast(pl.Int32).alias("_after"), pl.col("possession_id").cast(pl.Int32)).join_asof(
        s, left_on="_after", right_on="shot_frame", by="possession_id", strategy="forward", check_sortedness=False
    )  # fmt: skip
    return j.with_columns(
        (
            pl.col("shot_frame").is_not_null()
            & (pl.col("shot_frame") - pl.col("frame") <= window_frames)
        ).alias("shot")
    ).drop("_after", "shot_frame")


@dataclass(frozen=True)
class Surface:
    """Per held-out match: coefficients on the location basis."""

    kx: np.ndarray
    ky: np.ndarray
    coef: dict[int, np.ndarray]

    def basis(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return location_basis(x, y, self.kx, self.ky)

    def at(self, match_id: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        eta = np.clip(
            self.basis(np.asarray(x, np.float64), np.asarray(y, np.float64))
            @ self.coef[int(match_id)],
            -30,
            30,
        )
        return 1.0 / (1.0 + np.exp(-eta))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            kx=self.kx,
            ky=self.ky,
            mids=np.array(sorted(self.coef)),
            coef=np.vstack([self.coef[m] for m in sorted(self.coef)]),
        )

    @classmethod
    def load(cls, path: Path) -> "Surface":
        d = np.load(path)
        return cls(d["kx"], d["ky"], {int(m): c for m, c in zip(d["mids"], d["coef"], strict=True)})


def location_basis(x: np.ndarray, y: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    bx, by = rcs_basis(x, kx), rcs_basis(np.abs(y), ky)
    prod = (bx[:, :, None] * by[:, None, :]).reshape(bx.shape[0], -1)
    return np.column_stack([np.ones(x.size), bx, by, prod])


def fit_surface(rows: pl.DataFrame) -> Surface:
    """Leave-one-match-out fits over `match_id, x_m, y_m, shot`."""
    x, y = rows["x_m"].cast(pl.Float64).to_numpy(), rows["y_m"].cast(pl.Float64).to_numpy()
    kx, ky = rcs_knots(x, DF_X), rcs_knots(np.abs(y), DF_Y)
    X = location_basis(x, y, kx, ky)
    t = rows["shot"].cast(pl.Float64).to_numpy()
    mids = rows["match_id"].to_numpy()
    scale = np.maximum(np.abs(X).max(axis=0), 1e-12)
    Xs = X / scale
    coef = {}
    for m in np.unique(mids):
        keep = mids != m
        b = _logit(Xs[keep], t[keep], np.ones(int(keep.sum())), None, iters=60)
        if b is None:
            raise RuntimeError(f"danger surface did not converge without match {m}")
        coef[int(m)] = b / scale
    return Surface(kx, ky, coef)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(p)
    n1, n0 = float(y.sum()), float((1 - y).sum())
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
