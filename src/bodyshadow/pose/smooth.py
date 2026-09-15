"""Step 6 — Savitzky-Golay smoothing.

Per `(player, joint)` and per contiguous non-NaN run, fit a local polynomial of order
`pose.savgol_polyorder` over `pose.savgol_window_frames` frames (at the 25 fps pose rate: 11 frames
= 0.44 s). The filter is centred (zero phase), so it removes jitter without lagging behind direction
changes — unlike a moving average of the past. Runs shorter than the window use the largest odd
window that fits (still above the polynomial order); runs shorter than `polyorder + 2` stay
raw.
"""

import numpy as np
from scipy.signal import savgol_filter

from bodyshadow.pose.interpolate import nan_runs


def fitting_window(run_length: int, window: int, polyorder: int) -> int | None:
    """`window` if the run is long enough, else the largest odd one that fits; None → leave raw."""
    if run_length < polyorder + 2:
        return None
    w = min(window, run_length if run_length % 2 else run_length - 1)
    return w if w > polyorder else None


def smooth_savgol(pose: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Smoothed pose (a copy)."""
    if window % 2 == 0 or window <= polyorder:
        raise ValueError(f"savgol window must be odd and > polyorder, got {window}/{polyorder}")
    out = pose.copy()
    present = ~np.isnan(pose[..., 0])
    _, P, K = present.shape
    for p in range(P):
        for k in range(K):
            if not present[:, p, k].any():
                continue
            for s, e in zip(*nan_runs(present[:, p, k]), strict=True):
                w = fitting_window(int(e - s), window, polyorder)
                if w is not None:
                    out[s:e, p, k] = savgol_filter(
                        pose[s:e, p, k], w, polyorder, axis=0, mode="interp"
                    )
    return out
