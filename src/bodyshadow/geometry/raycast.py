"""Ray-capsule intersection (phase 3b): analytic, vectorised, float32, no mesh and no embree.

A capsule is every point within `r` of the bone segment `a -> b`, so a bounded ray hits it **iff**
the minimum distance between the ray segment and the bone segment is below `r` — closed form. The
hemispherical caps need no special case: clamping the bone parameter to `[0, 1]` makes the closest
point an endpoint, and distance-to-endpoint < r *is* the cap test.

    ray   P(s) = o + s d,  ||d|| = 1,  s in [0, L]        (bounded: a body behind the ball or
    bone   Q(t) = a + t e,  e = b - a,  t in [0, 1]        behind the goal line occludes nothing)

    w = o - a,  B = d.e,  C = e.e,  D = d.w,  E = e.w,  delta = C - B^2 >= 0

The full derivation and the case table are in `docs/geometry_notes.md`.

`EPS_LEN` and `EPS_PAR` are numerical tolerances, not modelling parameters: they are module
constants rather than config keys (the "no magic numbers" rule covers the latter). Everything is
computed in a frame translated so the ray origin is at zero, which keeps float32 magnitudes small
for far capsules without promoting to float64.
"""

from typing import Protocol

import numpy as np

from bodyshadow.geometry.capsules import CapsuleSet
from bodyshadow.geometry.vec import cross3

EPS_LEN = 1e-8  # m^2, on a squared segment length: below this a bone is a point (a sphere)
EPS_PAR = 1e-6  # relative, on delta / C: below this the ray and the bone are parallel
EPS_RAY_M = 1e-6  # m, shortest admissible ray: the ball is never on the goal plane
EPS_GRAZE = 1e-3  # rad, margin on the 90 deg grazing case in `capsule_cell_ranges`


class GridSpec(Protocol):
    """What this module needs of 3c's `GoalGrid`: the rectangle and its cell counts.

    `corners` are the four rectangle corners in cyclic order, starting at the `(ix, iz) = (0, 0)`
    end: `c1 - c0` spans the width (`nx` cells), `c3 - c0` the height (`nz` cells).
    """

    corners: np.ndarray  # (4, 3) float32
    nx: int
    nz: int


def _solve_st(
    B: np.ndarray, C: np.ndarray, D: np.ndarray, E: np.ndarray, L: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Constrained minimisers `(s, t)` of the squared distance, clamp-and-recompute.

    Ericson, *Real-Time Collision Detection* §5.1.9. The objective is convex in `(s, t)` over the
    rectangle `[0, L] x [0, 1]`, so clamping `s`, solving for `t`, and re-optimising `s` against a
    clamped endpoint reaches the constrained minimum. Every branch is a `np.where` over the whole
    array — no Python loop over rays or capsules.

    The parallel branch (`delta` lost to float32 cancellation) does **not** simply take `s = 0`:
    along a parallel line the objective is flat, so its constrained minimum sits at a bone endpoint,
    and the two endpoint candidates are compared. Picking `s = 0` instead costs millimetres on a
    *nearly* parallel pair — small, but larger than a brute-force search finds, which is exactly
    what `test_matches_brute_force` refuses to accept.
    """
    sphere = C < EPS_LEN  # zero-length bone: the closest point is `a` itself
    C_safe = np.where(sphere, np.float32(1.0), C)
    delta = C - B * B
    parallel = delta <= EPS_PAR * C_safe

    s_free = np.where(parallel, np.float32(0.0), (B * E - C * D) / np.where(parallel, 1.0, delta))
    s = np.clip(s_free, 0.0, L)
    t = (B * s + E) / C_safe

    below, above = t < 0.0, t > 1.0
    s = np.where(below, np.clip(-D, 0.0, L), s)
    s = np.where(above, np.clip(B - D, 0.0, L), s)
    t = np.clip(t, 0.0, 1.0)

    # parallel: compare the two bone endpoints. `|w|^2` is common to both, so it cancels out of the
    # comparison and the distances need not be formed in full.
    s_at_a = np.clip(-D, 0.0, L)
    s_at_b = np.clip(B - D, 0.0, L)
    g_at_a = s_at_a * s_at_a + 2.0 * s_at_a * D
    g_at_b = s_at_b * s_at_b + C - 2.0 * E + 2.0 * s_at_b * (D - B)
    prefer_b = g_at_b < g_at_a
    s = np.where(parallel, np.where(prefer_b, s_at_b, s_at_a), s)
    t = np.where(parallel, np.where(prefer_b, np.float32(1.0), np.float32(0.0)), t)

    s = np.where(sphere, s_at_a, s)
    t = np.where(sphere, np.float32(0.0), t)
    return s.astype(np.float32), t.astype(np.float32)


def segment_segment_dist2(
    o: np.ndarray, d: np.ndarray, L: np.ndarray, a: np.ndarray, e: np.ndarray
) -> np.ndarray:
    """Squared distance `(R, N)` between `R` bounded rays and `N` bone segments.

    `o` is `(3,)` (one origin per frame — every ray of a frame starts at the ball), `d` `(R, 3)`
    unit directions, `L` `(R,)` ray lengths, `a` and `e = b - a` `(N, 3)`. The dot products go
    through `einsum`, so the only `(R, N, 3)` temporary is the final difference vector.
    """
    o = np.asarray(o, dtype=np.float32).reshape(3)
    d = np.ascontiguousarray(d, dtype=np.float32).reshape(-1, 3)
    L = np.asarray(L, dtype=np.float32).reshape(-1, 1)
    aw = np.ascontiguousarray(a, dtype=np.float32).reshape(-1, 3) - o  # w = o - a = -aw
    e = np.ascontiguousarray(e, dtype=np.float32).reshape(-1, 3)

    B = np.einsum("rk,nk->rn", d, e, dtype=np.float32)
    D = -np.einsum("rk,nk->rn", d, aw, dtype=np.float32)
    C = np.einsum("nk,nk->n", e, e, dtype=np.float32)[None, :]
    E = -np.einsum("nk,nk->n", e, aw, dtype=np.float32)[None, :]

    s, t = _solve_st(B, C, D, E, L)
    diff = s[:, :, None] * d[:, None, :] - (aw[None, :, :] + t[:, :, None] * e[None, :, :])
    return np.einsum("rnk,rnk->rn", diff, diff, dtype=np.float32)


def _check_rays(d: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.ascontiguousarray(d, dtype=np.float32).reshape(-1, 3)
    L = np.asarray(L, dtype=np.float32).reshape(-1)
    if L.size != d.shape[0]:
        raise ValueError(f"d {d.shape} and L {L.shape} disagree on the ray count")
    if L.size and not np.all(L > EPS_RAY_M):
        raise ValueError("zero-length ray: the ball is on the goal plane")
    return d, L


def ray_hits_capsules(
    o: np.ndarray, d: np.ndarray, L: np.ndarray, caps: CapsuleSet, chunk: int
) -> np.ndarray:
    """`(R, N)` bool: does ray `i` hit capsule `n`? Dense; rays are processed in chunks of `chunk`.

    Kept for tests and small scenes — production goes through `ray_hits_pairs` after the culls.
    """
    d, L = _check_rays(d, L)
    e = caps.b - caps.a
    r2 = (caps.r * caps.r)[None, :]
    out = np.empty((d.shape[0], caps.r.size), dtype=bool)
    for lo in range(0, d.shape[0], max(int(chunk), 1)):
        hi = min(lo + max(int(chunk), 1), d.shape[0])
        out[lo:hi] = segment_segment_dist2(o, d[lo:hi], L[lo:hi], caps.a, e) < r2
    return out


def ray_hits_pairs(
    o: np.ndarray,
    d: np.ndarray,
    L: np.ndarray,
    caps: CapsuleSet,
    ray_idx: np.ndarray,
    cap_idx: np.ndarray,
) -> np.ndarray:
    """`(M,)` bool for an explicit list of `(ray, capsule)` pairs — the culled path (3c).

    Same kernel as the dense version, evaluated elementwise, so nothing of size `R x N` is ever
    allocated when most pairs have been culled away.
    """
    d, L = _check_rays(d, L)
    ray_idx = np.asarray(ray_idx, dtype=np.int64).reshape(-1)
    cap_idx = np.asarray(cap_idx, dtype=np.int64).reshape(-1)
    if ray_idx.size != cap_idx.size:
        raise ValueError(f"ray_idx {ray_idx.shape} and cap_idx {cap_idx.shape} differ in length")
    o = np.asarray(o, dtype=np.float32).reshape(3)
    dm, Lm = d[ray_idx], L[ray_idx]
    aw = caps.a[cap_idx] - o
    em = caps.b[cap_idx] - caps.a[cap_idx]

    B = np.einsum("mk,mk->m", dm, em, dtype=np.float32)
    D = -np.einsum("mk,mk->m", dm, aw, dtype=np.float32)
    C = np.einsum("mk,mk->m", em, em, dtype=np.float32)
    E = -np.einsum("mk,mk->m", em, aw, dtype=np.float32)

    s, t = _solve_st(B, C, D, E, Lm)
    diff = s[:, None] * dm - (aw + t[:, None] * em)
    dist2 = np.einsum("mk,mk->m", diff, diff, dtype=np.float32)
    return dist2 < caps.r[cap_idx] ** 2


def _plane_basis(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """`(origin, u_hat, v_hat, width, height)` of a rectangle given in cyclic corner order."""
    c = np.asarray(corners, dtype=np.float32).reshape(4, 3)
    u, v = c[1] - c[0], c[3] - c[0]
    w, h = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if w < EPS_RAY_M or h < EPS_RAY_M:
        raise ValueError("degenerate goal rectangle")
    return c[0], (u / w).astype(np.float32), (v / h).astype(np.float32), w, h


def cone_cull(
    o: np.ndarray, goal_corners: np.ndarray, centres: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """`(D,)` bool: may this bounding sphere block anything? Conservative — never culls a hit.

    The visible volume is the pyramid with apex at the ball and the goal rectangle as base. A
    sphere is kept if it is on the inner side of all four side planes (within its radius), in
    front of the ball and not beyond the goal plane. Spheres that fail any test have Omega = 0
    exactly, with no ray tests at all — this is what buys the phase-3 throughput budget.
    """
    o = np.asarray(o, dtype=np.float32).reshape(3)
    c = np.asarray(goal_corners, dtype=np.float32).reshape(4, 3)
    centres = np.asarray(centres, dtype=np.float32).reshape(-1, 3)
    radii = np.asarray(radii, dtype=np.float32).reshape(-1)
    rel = centres - o
    goal_centre = c.mean(axis=0)
    to_goal = goal_centre - o

    edges = c - o  # (4, 3): the four side planes, all at once
    n = cross3(edges, np.roll(edges, -1, axis=0))
    norms = np.sqrt(np.einsum("kj,kj->k", n, n))
    flat = norms < EPS_RAY_M  # the ball lies in that edge's plane: no information, keep all
    n = n / np.where(flat, 1.0, norms)[:, None]
    sign = np.sign(n @ to_goal)  # orient inward, whichever way the corners wind
    n = (n * np.where(sign == 0, 1.0, sign)[:, None]).astype(np.float32)
    inside = (rel @ n.T >= -radii[:, None]) | flat[None, :]
    keep = np.isfinite(rel).all(axis=1) & inside.all(axis=1)

    g = cross3(c[1] - c[0], c[3] - c[0])
    g = (g / np.sqrt(g @ g)).astype(np.float32)
    if g @ to_goal < 0:
        g = -g
    depth = rel @ g
    keep &= depth >= -radii  # in front of the ball
    keep &= depth <= to_goal @ g + radii  # not beyond the goal plane
    return keep


def capsule_cell_ranges(o: np.ndarray, caps: CapsuleSet, grid: GridSpec) -> np.ndarray:
    """`(N, 4) int32` inclusive `(ix0, ix1, iz0, iz1)` cell ranges a capsule can possibly block.

    Perspective projection from the ball maps the bone segment to a straight segment on the goal
    plane, so the box spans the two projected endpoints, widened by an upper bound on the radius
    the capsule's envelope projects to anywhere along it:

        alpha  = asin(r / dist_min)                      angular radius, at the closest bone point
        theta  = max angle between the goal normal and either endpoint direction (the angle to the
                 normal is geodesically convex along the arc, so its max is at an endpoint)
        A      = h (tan(theta + alpha) - tan(theta))     tilt-wise half-extent
        B      = h tan(alpha) / cos(theta)               cross-wise half-extent
        rad    = sqrt(A^2 + B^2)                         both grow with theta and alpha

    Cells outside that box cannot be hit by a ray touching the capsule, so 3c tests only the cells
    inside and `R x N` becomes `sum_n |cells_n|`. A capsule containing the ball, reaching behind
    it, or grazing (`theta + alpha` near 90 deg) falls back to the whole grid; one entirely behind
    the ball gets an empty range (`ix0 > ix1`).
    """
    o = np.asarray(o, dtype=np.float32).reshape(3)
    origin, u_hat, v_hat, width, height = _plane_basis(grid.corners)
    nx, nz = int(grid.nx), int(grid.nz)
    n_hat = cross3(u_hat, v_hat).astype(np.float32)
    h = float(n_hat @ (origin - o))
    if h < 0:  # orient the normal from the ball toward the goal plane
        n_hat, h = -n_hat, -h

    a, b, r = caps.a - o, caps.b - o, caps.r
    e = b - a
    ee = np.einsum("nk,nk->n", e, e)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.clip(-np.einsum("nk,nk->n", a, e) / np.where(ee > EPS_LEN, ee, np.nan), 0.0, 1.0)
        closest = a + np.nan_to_num(t)[:, None] * e
        dist_min = np.linalg.norm(closest, axis=1)
        alpha = np.arcsin(np.clip(r / np.where(dist_min > 0, dist_min, np.nan), 0.0, 1.0))

        depth = np.stack([a @ n_hat, b @ n_hat], axis=1)  # (N, 2)
        norms = np.linalg.norm(np.stack([a, b], axis=1), axis=2)  # (N, 2)
        cos_t = np.clip(depth / np.where(norms > 0, norms, np.nan), -1.0, 1.0)
        theta = np.arccos(cos_t).max(axis=1)

        tan_a, tan_t = np.tan(alpha), np.tan(theta)
        rad = np.hypot(h * (np.tan(theta + alpha) - tan_t), h * tan_a / np.cos(theta))

        p = np.stack([a, b], axis=1) * (h / depth)[:, :, None]  # (N, 2, 3), relative to the ball
        q = p + (o - origin)
        u, v = q @ u_hat, q @ v_hat  # (N, 2) each

    du, dv = width / nx, height / nz
    ix0 = np.clip(np.ceil((u.min(axis=1) - rad) / du - 0.5), 0, nx - 1)
    ix1 = np.clip(np.floor((u.max(axis=1) + rad) / du - 0.5), -1, nx - 1)
    iz0 = np.clip(np.ceil((v.min(axis=1) - rad) / dv - 0.5), 0, nz - 1)
    iz1 = np.clip(np.floor((v.max(axis=1) + rad) / dv - 0.5), -1, nz - 1)
    out = np.stack([ix0, ix1, iz0, iz1], axis=1)

    empty = (depth.max(axis=1) + r <= 0) | ~np.isfinite(dist_min)  # behind the ball, or no capsule
    full = ~empty & (
        (dist_min <= r)  # the ball is inside the capsule
        | (depth.min(axis=1) <= 0)  # part of it reaches behind the ball: the image is unbounded
        | (theta + alpha >= 0.5 * np.pi - EPS_GRAZE)  # grazing: the bound blows up
        | ~np.isfinite(u).all(axis=1)
        | ~np.isfinite(rad)
    )
    out[full] = [0, nx - 1, 0, nz - 1]
    out[empty] = [1, 0, 1, 0]
    return out.astype(np.int32)
