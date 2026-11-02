"""Reaction speed after an opponent's pass (phase 7g, `docs/phase7g_analysis_plan.md` §2-4).

**2D onset:** with `u` the unit vector from the defender at the window's start to the pass's end, the first
time the velocity along `u` has risen by `reaction.dv_mps` over its starting value and stays there for
`reaction.hold_s`, interpolated between frames. The hold must finish inside the window, in the real and the
placebo window alike. Censored moments count as the window's length.

**Pre-pass placebo:** the same rule on the window ending at release. A defender cannot react to a pass
not yet played, so a measure that behaves the same there is movement, not reaction.

**3D onset:** the first time the hip or shoulder facing rotates toward `u` faster than
`reaction.yaw_rate_dps`, or the pelvis accelerates along `u` beyond `reaction.acc_mps2`, each held.
"""

import numpy as np
from scipy.signal import savgol_filter

DEG = 180.0 / np.pi
YAW_WINDOW, ACC_WINDOW = 5, 9
MIN_POSE_SHARE = 0.8


def onset_latency(along: np.ndarray, dt: float, dv: float, hold_frames: int) -> tuple[float, bool]:
    """`(latency_s, censored)`; `along` covers the window, frame 0 at its start. NaN never qualifies."""
    a = np.asarray(along, np.float64)
    window = (a.size - 1) * dt
    if a.size < 2 or not np.isfinite(a[0]):
        return window, True
    d = a - a[0]
    ok = np.nan_to_num(d, nan=-np.inf) >= dv
    for i in range(1, a.size - hold_frames):
        if ok[i : i + hold_frames + 1].all():
            prev = d[i - 1]
            frac = (
                1.0
                if not np.isfinite(prev) or d[i] == prev
                else float(np.clip((dv - prev) / (d[i] - prev), 0.0, 1.0))
            )
            return (i - 1 + frac) * dt, False
    return window, True


def first_held(signal: np.ndarray, threshold: float, hold_frames: int) -> int | None:
    ok = np.nan_to_num(signal, nan=-np.inf) >= threshold
    for i in range(signal.size - hold_frames):
        if ok[i : i + hold_frames + 1].all():
            return i
    return None


def _filled(x: np.ndarray) -> np.ndarray | None:
    """Linear fill of a `(T, 2)` track; None when too few frames exist."""
    good = np.isfinite(x).all(axis=1)
    if good.mean() < MIN_POSE_SHARE or good.sum() < 2:
        return None
    t = np.arange(x.shape[0])
    return np.column_stack([np.interp(t, t[good], x[good, j]) for j in range(2)])


def _line_normal(left: np.ndarray, right: np.ndarray, facing: np.ndarray) -> np.ndarray:
    """Unit normal of the joint line, signed by `facing` (`(T, 2)`, nose minus neck)."""
    line = right - left
    n = np.column_stack([-line[:, 1], line[:, 0]])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    sign = np.sign((n * facing).sum(axis=1))
    sign = np.where(sign == 0, 1.0, sign)
    return n * sign[:, None]


def onset_3d(
    joints: dict[str, np.ndarray], u: np.ndarray, fps: int, cfg
) -> tuple[float, bool] | None:
    """`(latency_s, censored)` from raw pose tracks over the window; None if the joints are too sparse.

    `joints` holds `(T, 2)` tracks for `midHip, lHip, rHip, lShoulder, rShoulder, neck, nose`.
    """
    r = cfg.reaction
    T = next(iter(joints.values())).shape[0]
    window = (T - 1) / fps
    tr = {k: _filled(v) for k, v in joints.items()}
    if any(v is None for v in tr.values()) or T < ACC_WINDOW:
        return None
    hold = int(round(float(r.hold_3d_s) * fps))
    dt = 1.0 / fps
    facing = tr["nose"] - tr["neck"]
    starts = []
    for a, b in (("lHip", "rHip"), ("lShoulder", "rShoulder")):
        n = _line_normal(tr[a], tr[b], facing)
        angle = np.arccos(np.clip((n * u).sum(axis=1), -1.0, 1.0)) * DEG
        rate = -savgol_filter(angle, YAW_WINDOW, 2, deriv=1, delta=dt)
        starts.append(first_held(rate, float(r.yaw_rate_dps), hold))
    along = tr["midHip"] @ u
    acc = savgol_filter(along, ACC_WINDOW, 2, deriv=2, delta=dt)
    starts.append(first_held(acc, float(r.acc_mps2), hold))
    found = [s for s in starts if s is not None]
    return (min(found) * dt, False) if found else (window, True)
