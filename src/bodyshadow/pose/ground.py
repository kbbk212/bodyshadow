"""Step 2 — ground anchoring.

The provider's `z` is accurate relative to the player but its datum drifts (Phase 0 q11: slow drift
p95 10 cm → anchoring REQUIRED). Per player-frame, `m_t` = the lowest available foot joint. The
offset is `rolling_median(m, window) − ground_joint_height_m`, centred and NaN-aware, and is
subtracted from every joint's `z`. A rolling median rather than the per-frame minimum, so a
0.3–0.5 s jump or header survives as real elevation.

Modes (`pose.ground_anchor`, a Phase 5b sensitivity axis): `rolling` (default), `per_frame` (use
`m_t` directly), `none` (zero offset). A frame with no foot joint anywhere in its window gets a NaN
offset, and so does an offset larger than `pose.ground_max_abs_offset_m` (it comes from a window
with one or two stray foot samples, not from datum drift, which stays within ~0.2 m); the pipeline
treats those player-frames as unusable.
"""

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MODES = ("rolling", "per_frame", "none")


def odd_window(frames: float) -> int:
    """Round to an odd frame count of at least 1 (centred windows need a middle sample)."""
    w = max(1, int(round(frames)))
    return w if w % 2 else w + 1


def rolling_nanmedian(x: np.ndarray, window: int) -> np.ndarray:
    """Centred NaN-aware rolling median over axis 0 of `x (F, P)`; all-NaN windows give NaN."""
    half = window // 2
    padded = np.pad(x, ((half, half), (0, 0)), constant_values=np.nan)
    windows = sliding_window_view(padded, window, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slice -> NaN, as intended
        return np.nanmedian(windows, axis=-1).astype(np.float32)


def ground_offsets(
    pose: np.ndarray,
    foot_idx: list[int],
    window: int,
    joint_height_m: float,
    mode: str,
    max_abs_offset_m: float = np.inf,
) -> np.ndarray:
    """Per player-frame `z` offset `(F, P)` to subtract so the lowest foot joint sits at
    `joint_height_m` above the turf; NaN where no foot joint is available or the offset is
    implausibly large."""
    if mode not in MODES:
        raise ValueError(f"pose.ground_anchor must be one of {MODES}, got {mode!r}")
    F, P = pose.shape[:2]
    if mode == "none":
        return np.zeros((F, P), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # player-frames without feet -> NaN
        lowest = np.nanmin(pose[:, :, foot_idx, 2], axis=-1)
    if mode == "rolling":
        lowest = rolling_nanmedian(lowest, window)
    offsets = (lowest - np.float32(joint_height_m)).astype(np.float32)
    with np.errstate(invalid="ignore"):
        offsets[np.abs(offsets) > max_abs_offset_m] = np.nan
    return offsets


def anchor(pose: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Subtract `offsets (F, P)` from every joint's `z` (a copy)."""
    out = pose.copy()
    out[..., 2] -= offsets[:, :, None]
    return out
