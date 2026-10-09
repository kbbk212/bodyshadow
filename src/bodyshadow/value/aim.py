"""Aim prior over the goal mouth (phase 5a): where a shooter is assumed to aim.

An assumption, not a fitted model: no parameter is estimated from shots (`docs/assumptions.md`).
Placement preference on the goal plane, in goal-local `y in [-W/2, W/2]` (across) and
`z in [0, H]` (up), is a product of two truncated mixtures:

    m(y, z) = [ post_weight * (N(y; -W/2 + inset) + N(y; W/2 - inset)) / 2 + (1 - post_weight) / W ]
            x [ low_bias * N(z; z_low) + (1 - low_bias) / H ]

Shooters aim in *direction* space, so a cell's probability is its preference times the solid angle
it subtends from the ball: `q_i ∝ m_i * w_i`. With `post_weight = low_bias = 0` the prior is
uniform over directions, `q_i = w_i / sum(w)` — which is what makes it consistent with the
solid-angle weighting of design decision 3.

`placement` depends on the goal only, so it is computed once per grid; `aim_prior` is per ball.
Parameters come from any mapping with the `geometry.aim_prior` keys, so the 5b sweep can pass a
plain dict.
"""

from collections.abc import Mapping
from math import erf, sqrt

import numpy as np

from bodyshadow.geometry.goal import GoalGrid


def _truncated_normal(x: np.ndarray, mu: float, sigma: float, lo: float, hi: float) -> np.ndarray:
    """Normal density renormalised to `[lo, hi]`, so mixture weights mean what they say."""

    def cdf(v: float) -> float:
        return 0.5 * (1.0 + erf((v - mu) / (sigma * sqrt(2.0))))

    mass = cdf(hi) - cdf(lo)
    dens = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * sqrt(2.0 * np.pi))
    return dens / mass


def goal_local(grid: GoalGrid) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Cell centres as `(y, z, W, H)`: across from the goal centre, up from the ground."""
    across = grid.corners[1] - grid.corners[0]  # corners run cyclically from (ix, iz) = (0, 0)
    width = float(np.linalg.norm(across))
    up = grid.corners[3] - grid.corners[0]
    height = float(np.linalg.norm(up))
    rel = grid.centres - grid.corners[0]
    y = rel @ (across / width) - 0.5 * width
    z = rel @ (up / height)
    return y.astype(np.float64), z.astype(np.float64), width, height


def placement(grid: GoalGrid, p: Mapping) -> np.ndarray:
    """`(R,)` placement preference `m` per cell (unnormalised; independent of the ball)."""
    y, z, width, height = goal_local(grid)
    half = 0.5 * width
    sy, inset = float(p["sigma_y_m"]), float(p["inset_m"])
    posts = 0.5 * (
        _truncated_normal(y, -half + inset, sy, -half, half)
        + _truncated_normal(y, half - inset, sy, -half, half)
    )
    pw, lb = float(p["post_weight"]), float(p["low_bias"])
    across = pw * posts + (1.0 - pw) / width
    low = _truncated_normal(z, float(p["z_low_m"]), float(p["sigma_z_m"]), 0.0, height)
    up = lb * low + (1.0 - lb) / height
    return across * up


def aim_prior(m: np.ndarray, w: np.ndarray) -> np.ndarray:
    """`(R,)` float32 aim distribution `q`, summing to 1: preference `m` times solid angle `w`."""
    q = np.asarray(m, dtype=np.float64) * np.nan_to_num(np.asarray(w, dtype=np.float64))
    total = q.sum()
    if total <= 0:
        raise ValueError("aim prior has no mass: the ball sees no part of the goal")
    return (q / total).astype(np.float32)
