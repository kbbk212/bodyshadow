"""Step 1 — error mask.

SkillCorner gives no confidence score; each joint carries `p90_mae`, the radius within which the
provider's error falls 90 % of the time. Joints whose radius exceeds `pose.max_joint_err_cm` are set
to NaN. The error array itself is kept: it feeds the Phase 5b `joint_jitter` sensitivity axis.
"""

import numpy as np


def mask_high_error(pose: np.ndarray, err: np.ndarray, max_err_m: float) -> np.ndarray:
    """`pose (F, P, K, 3)` with joints where `err (F, P, K) > max_err_m` set to NaN (a copy)."""
    out = pose.copy()
    out[err > max_err_m] = np.nan
    return out
