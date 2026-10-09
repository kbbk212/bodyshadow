"""The shot-value function `V` (phase 5a) — an assumption, not a fit.

    V(ball, bodies, keeper) = base(ball) * sum_i q_i (1 - h_i) (1 - s_i)

`q` the aim prior (`value/aim.py`), `h_i` = cell `i` blocked by any outfield defender (the union of
the hit matrix), `s` keeper coverage (`value/keeper.py`), `base` the location term below. Read it as
*how likely a shot from here is to score if the shooter aims per the prior and anything that meets
a blocked ray or the keeper's reach is stopped*. The geometric twin reported beside every `V` is
the aim-weighted occluded solid angle `Omega_q = sum_i q_i h_i`.

Location term: `base = sigmoid(a + b_angle * alpha + c_dist * d)`, `alpha` the goal's horizontal
opening angle from the ball (rad), `d` the horizontal distance to the goal centre (m). Defaults give
about 0.27 at the penalty spot and 0.02 at 30 m central — a sensible shape, not fitted to shots.
"""

from collections.abc import Mapping

import numpy as np

from bodyshadow.geometry.frames import GoalFrame


def location_base(ball: np.ndarray, goal: GoalFrame, value: Mapping) -> float:
    """`base(ball)`; 0 behind the goal line or beyond `max_shot_distance_m` (skipped in 5b)."""
    ball = np.asarray(ball, dtype=np.float64).reshape(3)
    centre = np.asarray(goal.centre, dtype=np.float64)
    n = np.asarray(goal.normal, dtype=np.float64)
    across = np.asarray(goal.across, dtype=np.float64)
    up = np.asarray(goal.up, dtype=np.float64)

    def horizontal(v: np.ndarray) -> np.ndarray:
        return v - (v @ up) * up

    rel = ball - centre
    if rel @ n <= 0:
        return 0.0
    d = float(np.linalg.norm(horizontal(rel)))
    if d > float(value["max_shot_distance_m"]):
        return 0.0
    u, v = (horizontal(centre + s * 0.5 * goal.width * across - ball) for s in (-1.0, 1.0))
    alpha = float(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v))
    prm = value["v_params"]
    logit = float(prm["a"]) + float(prm["b_angle"]) * alpha + float(prm["c_dist"]) * d
    return float(1.0 / (1.0 + np.exp(-logit)))


def shot_value(base: float, q: np.ndarray, blocked: np.ndarray, s: np.ndarray) -> float:
    """The formula, nothing else: `base * sum q (1 - h) (1 - s)`."""
    open_ = (~np.asarray(blocked, dtype=bool)).astype(np.float64)
    return float(base * np.sum(q * open_ * (1.0 - np.asarray(s, dtype=np.float64))))


def aim_weighted_occlusion(q: np.ndarray, blocked: np.ndarray) -> float:
    """`Omega_q = sum q_i h_i`: the share of aimed-at goal the bodies block."""
    return float(np.sum(np.asarray(q, dtype=np.float64)[np.asarray(blocked, dtype=bool)]))
