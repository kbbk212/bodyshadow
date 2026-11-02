"""Control field and dangerous-space exposure (phase 7i, `docs/phase7i_analysis_plan.md` §2).

    T_i(c) = reaction + max(0, |c - (x_i + v_i * reaction)| - reach) / v_max + extra_i
    w_i(c) = exp(-T_i(c) / tau)
    P_att(c) = sum_att w / (sum_att w + sum_def w)
    E = sum_c D(c) * A(c) * P_att(c)

Only one defender's `w` changes between `E`, `E without i` and `E with i at the ghost`, so the three
come from the same two sums and a frame costs a few array operations.
"""

from collections.abc import Mapping

import numpy as np


def pitch_grid(length_m: float, width_m: float, step_m: float) -> np.ndarray:
    """Cell centres `(G, 2)`: x across the length, y across the width, attack toward +x."""
    xs = np.arange(-0.5 * length_m + 0.5 * step_m, 0.5 * length_m, step_m, dtype=np.float32)
    ys = np.arange(-0.5 * width_m + 0.5 * step_m, 0.5 * width_m, step_m, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()])


def influence(
    xy: np.ndarray, v: np.ndarray, grid: np.ndarray, p: Mapping, extra: np.ndarray | None = None
) -> np.ndarray:
    """`w (P, G)`: exp(-arrival / tau) per player and cell; a NaN velocity counts as still."""
    r = float(p["reaction_s"])
    start = xy + np.nan_to_num(v) * r
    d = np.sqrt(((grid[None, :, :] - start[:, None, :]) ** 2).sum(axis=2))
    t = r + np.maximum(d - float(p["reach_m"]), 0.0) / float(p["v_max_mps"])
    if extra is not None:
        t = t + extra[:, None]
    return np.exp(-t / float(p["tau_s"]))


def exposure(att: np.ndarray, dfd: np.ndarray, weights: np.ndarray) -> float:
    """`E`, with `att` and `dfd` the summed influences `(G,)`."""
    return float((weights * att / (att + dfd)).sum())


def remove_one(att: np.ndarray, dfd: np.ndarray, w: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """`E` with each defender in `w (D, G)` taken off the pitch; `dfd` is the full sum."""
    rest = np.maximum(dfd[None, :] - w, 0.0)
    return (weights[None, :] * att[None, :] / (att[None, :] + rest)).sum(axis=1)


def replace_one(
    att: np.ndarray, dfd: np.ndarray, w: np.ndarray, ghost: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """`E` with each defender in `w (D, G)` moved to their ghost `ghost (D, G)`."""
    rest = np.maximum(dfd[None, :] - w + ghost, 0.0)
    return (weights[None, :] * att[None, :] / (att[None, :] + rest)).sum(axis=1)


def ball_weight(grid: np.ndarray, ball: np.ndarray, ball_reach_m: float | None) -> np.ndarray:
    if ball_reach_m is None:
        return np.ones(grid.shape[0], np.float32)
    return np.exp(-np.sqrt(((grid - ball) ** 2).sum(axis=1)) / float(ball_reach_m))
