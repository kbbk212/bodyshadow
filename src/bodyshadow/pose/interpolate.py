"""Step 5 — gap interpolation.

Per `(player, joint)` series, NaN runs bounded on both sides and no longer than
`pose.max_gap_frames` are filled linearly (all three axes together). Longer runs stay NaN; nothing
is extrapolated at the ends of a series. Most gaps are long (the player left the camera view,
Phase 0 q04), so this only bridges short dropouts.
"""

import numpy as np


def nan_runs(missing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) indices of True runs in a 1-D bool array."""
    d = np.diff(np.concatenate(([0], missing.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def interpolate_gaps(pose: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Filled pose (a copy) and `filled (F, P, K)` marking interpolated joints."""
    out = pose.copy()
    missing = np.isnan(pose[..., 0])
    filled = np.zeros(missing.shape, dtype=bool)
    F, P, K = missing.shape
    if max_gap <= 0 or F < 3:
        return out, filled
    for p in range(P):
        for k in range(K):
            m = missing[:, p, k]
            if not m.any() or m.all():
                continue
            for s, e in zip(*nan_runs(m), strict=True):
                if s == 0 or e == F or e - s > max_gap:
                    continue
                w = (np.arange(1, e - s + 1, dtype=np.float32) / np.float32(e - s + 1))[:, None]
                out[s:e, p, k] = out[s - 1, p, k] + w * (out[e, p, k] - out[s - 1, p, k])
                filled[s:e, p, k] = True
    return out, filled
