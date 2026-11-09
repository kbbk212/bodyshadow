"""Head direction and scans from 3D pose (phase 7h, `docs/phase7h_analysis_plan.md` §2).

Yaw is the horizontal direction in degrees. **Head:** ear midpoint to nose, or the normal to the
ear line signed by the nose. **Torso:** the normal to the shoulder line, signed by nose minus neck.
Missing joints stay NaN.

**Scan:** the angle to the ball leaves by at least `min_swing` and comes back by at least
`min_swing`, all inside `max_return_s`, over valid frames. The swing must lie inside the window.
"""

import numpy as np

DEG = 180.0 / np.pi


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a, np.float64) + 180.0) % 360.0 - 180.0


def direction_deg(v: np.ndarray) -> np.ndarray:
    """Heading of `(T, 2)` vectors."""
    v = np.asarray(v, np.float64)
    return np.arctan2(v[:, 1], v[:, 0]) * DEG


def ear_midpoint(l_ear: np.ndarray, r_ear: np.ndarray) -> np.ndarray:
    return (np.asarray(l_ear, np.float64) + np.asarray(r_ear, np.float64)) / 2.0


def yaw_nose(nose: np.ndarray, l_ear: np.ndarray, r_ear: np.ndarray) -> np.ndarray:
    return direction_deg(np.asarray(nose, np.float64) - ear_midpoint(l_ear, r_ear))


def yaw_normal(left: np.ndarray, right: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Normal to the `left`-`right` line, on the side `front` (`(T, 2)` vectors) points to."""
    line = np.asarray(right, np.float64) - np.asarray(left, np.float64)
    n = np.column_stack([-line[:, 1], line[:, 0]])
    sign = np.sign((n * np.asarray(front, np.float64)).sum(axis=1))
    return direction_deg(n * np.where(sign == 0, 1.0, sign)[:, None])


def yaw_ears(nose: np.ndarray, l_ear: np.ndarray, r_ear: np.ndarray) -> np.ndarray:
    return yaw_normal(l_ear, r_ear, np.asarray(nose, np.float64) - ear_midpoint(l_ear, r_ear))


def yaw_torso(
    l_shoulder: np.ndarray, r_shoulder: np.ndarray, nose: np.ndarray, neck: np.ndarray
) -> np.ndarray:
    return yaw_normal(l_shoulder, r_shoulder, np.asarray(nose, np.float64) - neck)


def angle_to(yaw: np.ndarray, origin: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Unsigned angle, degrees, between `yaw` and the bearing from `origin` to `target`."""
    bearing = direction_deg(np.asarray(target, np.float64) - origin)
    return np.abs(wrap_deg(yaw - bearing))


def count_swings(x: np.ndarray, fps: int, min_swing: float, max_return_s: float) -> int:
    """Non-overlapping out-and-back swings of `x`, §2. A NaN inside a swing rules it out."""
    x = np.asarray(x, np.float64)
    if x.size < 3:
        return 0
    limit = int(round(max_return_s * fps))
    peaks = np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] >= x[2:])) + 1
    count, floor = 0, 0
    for p in peaks:
        if p <= floor:
            continue
        top, level = x[p], x[p] - min_swing
        s = p - 1
        while s >= floor and np.isfinite(x[s]) and x[s] > level and x[s] < top:
            s -= 1
        if s < floor or not np.isfinite(x[s]) or x[s] > level:
            continue
        e = p + 1
        while e < x.size and np.isfinite(x[e]) and x[e] > level and x[e] <= top:
            e += 1
        if e >= x.size or not np.isfinite(x[e]) or x[e] > level:
            continue
        if e - s <= limit:
            count += 1
            floor = e
    return count
