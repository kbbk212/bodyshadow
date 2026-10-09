"""Keeper coverage of the goal mouth (phase 5a).

The goalkeeper is a **point** from tracking, never a pose body: keepers dive, so a standing-pose
capsule model would be wrong, and the counterfactual concerns outfield defenders only.

The keeper's reach point `k = (x, y, reach_height_m)` is projected onto the goal plane from the
ball: `k' = ball + t (k - ball)` with `t` chosen so `k'` lies in the plane. Coverage of cell `i` is

    s_i = s_max * exp(-|c_i - k'|^2 / (2 sigma_k^2)),   sigma_k = sigma_k0 * t

`t` (= distance ball -> goal plane over distance ball -> keeper, along that ray) is the central
projection's magnification: a keeper off their line, closer to the ball, covers more of the goal.
A keeper level with or behind the ball (`t` undefined or negative) covers nothing.
"""

from collections.abc import Mapping

import numpy as np

from bodyshadow.geometry.goal import GoalGrid


def keeper_coverage(
    grid: GoalGrid, ball: np.ndarray, keeper_xy: np.ndarray | None, p: Mapping
) -> np.ndarray:
    """`(R,)` float32 coverage `s_i in [0, s_max]`; 0 with no keeper (flagged upstream)."""
    out = np.zeros(grid.n_cells, dtype=np.float32)
    if keeper_xy is None or not np.isfinite(keeper_xy).all():
        return out
    ball = np.asarray(ball, dtype=np.float64).reshape(3)
    k = np.array([keeper_xy[0], keeper_xy[1], float(p["reach_height_m"])], dtype=np.float64)
    n = grid.normal.astype(np.float64)
    plane = grid.centres[0].astype(np.float64)
    toward = (k - ball) @ n  # < 0 when the keeper is between the ball and the goal
    if toward >= 0:
        return out
    t = ((plane - ball) @ n) / toward
    if t < 1.0:  # the keeper is behind the goal plane: no projection in front of the line
        return out
    k_proj = ball + t * (k - ball)
    sigma = float(p["sigma_k0_m"]) * t
    d2 = np.sum((grid.centres.astype(np.float64) - k_proj) ** 2, axis=1)
    out[:] = float(p["s_max"]) * np.exp(-d2 / (2.0 * sigma * sigma))
    return out
