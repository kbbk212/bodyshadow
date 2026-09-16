"""Small vector helpers shared by the geometry modules (phase 3).

`np.cross` on 3-vectors goes through `moveaxis` and `normalize_axis_tuple`, which cost more than
the arithmetic: on the phase 3c benchmark it was the single largest item in a frame, about a
quarter of the engine's time. `cross3` is the same product without that machinery.
"""

import numpy as np


def cross3(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Cross product over the last axis, broadcasting like the operands."""
    u0, u1, u2 = u[..., 0], u[..., 1], u[..., 2]
    v0, v1, v2 = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0], axis=-1)
