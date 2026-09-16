"""Projected width: how wide a body is across a line of travel (phase 3c).

Each capsule projects onto the lateral axis `n = normalise(z_hat x u_h)` (`u_h` the horizontal part
of the direction of travel) as the interval `[min(a.n, b.n) - r, max(a.n, b.n) + r]`. Two numbers
come out of a defender's intervals:

- `union_m`  — the length actually covered. An outstretched arm separated from the torso by a gap
  contributes its own width and *not* the gap. This is the headline measure, and it is exactly why
  capsules beat a convex hull (design decision 1 of the high-level plan).
- `extent_m` — outermost minus innermost, the hull-like number, returned so the difference between
  "what the body covers" and "how far it reaches" can be reported.

`z_band` clips the capsules to a height band in parameter space before projecting — a ground pass
is not blocked by a raised arm — dropping capsules that lie entirely outside it.
"""

from dataclasses import dataclass

import numpy as np

from bodyshadow.geometry.capsules import CapsuleSet
from bodyshadow.geometry.vec import cross3

UP = np.array([0.0, 0.0, 1.0], dtype=np.float32)
EPS_DIR = 1e-6  # a direction with no horizontal part has no lateral axis


@dataclass(frozen=True)
class WidthResult:
    union_m: np.ndarray  # (D,) float32, NaN where the defender has no capsule in the band
    extent_m: np.ndarray  # (D,) float32


def lateral_axis(direction: np.ndarray) -> np.ndarray:
    """Unit vector across the horizontal part of `direction`; sign-independent by construction."""
    d = np.asarray(direction, dtype=np.float32).reshape(3).copy()
    d[2] = 0.0
    n = np.linalg.norm(d)
    if n < EPS_DIR:
        raise ValueError("direction has no horizontal part: the lateral axis is undefined")
    return cross3(UP, d / n).astype(np.float32)


def _clip_to_band(
    a: np.ndarray, b: np.ndarray, r: np.ndarray, z_band: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip each capsule's axis to `z in [z0 - r, z1 + r]`; `keep` marks those still in the band."""
    z0, z1 = float(z_band[0]), float(z_band[1])
    lo, hi = z0 - r, z1 + r
    dz = b[:, 2] - a[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        t_lo = (lo - a[:, 2]) / np.where(np.abs(dz) > EPS_DIR, dz, np.nan)
        t_hi = (hi - a[:, 2]) / np.where(np.abs(dz) > EPS_DIR, dz, np.nan)
    t0 = np.clip(np.minimum(t_lo, t_hi), 0.0, 1.0)
    t1 = np.clip(np.maximum(t_lo, t_hi), 0.0, 1.0)
    flat = ~(np.abs(dz) > EPS_DIR)  # horizontal capsule: in or out as a whole
    t0 = np.where(flat, 0.0, t0)
    t1 = np.where(flat, 1.0, t1)
    e = b - a
    a2 = a + t0[:, None] * e
    b2 = a + t1[:, None] * e
    keep = (np.maximum(a2[:, 2], b2[:, 2]) >= lo) & (np.minimum(a2[:, 2], b2[:, 2]) <= hi)
    return a2, b2, keep


def projected_width(
    caps: CapsuleSet, direction: np.ndarray, z_band: tuple[float, float] | None = None
) -> WidthResult:
    """Per-defender `union_m` and `extent_m` across `direction`, optionally within a height band."""
    n_hat = lateral_axis(direction)
    union = np.full(caps.n_owners, np.nan, dtype=np.float32)
    extent = np.full(caps.n_owners, np.nan, dtype=np.float32)
    if caps.owner.size == 0:
        return WidthResult(union_m=union, extent_m=extent)

    a, b, r, owner = caps.a, caps.b, caps.r, caps.owner
    if z_band is not None:
        a, b, keep = _clip_to_band(a, b, r, z_band)
        a, b, r, owner = a[keep], b[keep], r[keep], owner[keep]
        if owner.size == 0:
            return WidthResult(union_m=union, extent_m=extent)

    pa, pb = a @ n_hat, b @ n_hat
    start = np.minimum(pa, pb) - r
    end = np.maximum(pa, pb) + r

    order = np.lexsort((start, owner))  # by owner, then by interval start
    owner_s, start_s, end_s = owner[order], start[order], end[order]

    # `np.maximum.accumulate` cannot reset per owner, so shift each owner's intervals onto its own
    # stretch of the axis, wider than the whole scene: one accumulate then covers every owner.
    span = float(end_s.max() - start_s.min()) + 1.0
    off = owner_s.astype(np.float64) * (2.0 * span)
    s2, e2 = start_s + off, end_s + off
    prev = np.concatenate([[-np.inf], np.maximum.accumulate(e2)[:-1]])
    covered = np.maximum(e2 - np.maximum(s2, prev), 0.0)

    covered_sum = np.zeros(caps.n_owners, dtype=np.float32)
    np.add.at(covered_sum, owner_s, covered.astype(np.float32))
    lo = np.full(caps.n_owners, np.inf, dtype=np.float32)
    hi = np.full(caps.n_owners, -np.inf, dtype=np.float32)
    np.minimum.at(lo, owner_s, start_s.astype(np.float32))
    np.maximum.at(hi, owner_s, end_s.astype(np.float32))
    seen = np.isfinite(lo)  # owners with no capsule in the band keep their NaN
    union[seen] = covered_sum[seen]
    extent[seen] = hi[seen] - lo[seen]
    return WidthResult(union_m=union, extent_m=extent)
