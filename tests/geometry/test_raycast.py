"""Phase 3b: the ray-capsule kernel. Analytic cases first, then brute force and invariance."""

import os

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from scipy.optimize import minimize

from bodyshadow.geometry.capsules import CapsuleSet
from bodyshadow.geometry.raycast import (
    capsule_cell_ranges,
    cone_cull,
    ray_hits_capsules,
    ray_hits_pairs,
    segment_segment_dist2,
)

# float32 at pitch scale: a squared distance carries ~1e-4 m^2 of representation noise at 60 m,
# so comparisons against a float64 reference use a distance-scaled tolerance, not a bare 1e-5.
TOL2 = 1e-4


def caps_of(a, b, r) -> CapsuleSet:
    a = np.asarray(a, dtype=np.float32).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 3)
    r = np.asarray(r, dtype=np.float32).reshape(-1)
    n = r.size
    return CapsuleSet(
        a=a,
        b=b,
        r=r,
        owner=np.zeros(n, dtype=np.int32),
        seg=np.arange(n, dtype=np.int8),
        n_owners=1,
        usable=np.ones(1, dtype=bool),
    )


def ray(o, target) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit direction and length of the bounded ray from `o` to `target`."""
    o = np.asarray(o, dtype=np.float32)
    v = np.asarray(target, dtype=np.float32) - o
    L = np.linalg.norm(v, axis=-1, keepdims=True)
    return o, (v / L).astype(np.float32).reshape(-1, 3), L.astype(np.float32).reshape(-1)


def dist2(o, target, a, b) -> float:
    o, d, L = ray(o, target)
    a = np.asarray(a, dtype=np.float32).reshape(1, 3)
    e = np.asarray(b, dtype=np.float32).reshape(1, 3) - a
    return float(segment_segment_dist2(o, d, L, a, e)[0, 0])


def brute_dist2(o, d, L, a, e, n: int = 400) -> float:
    """Reference minimum over a dense `(s, t)` grid, refined with L-BFGS-B, in float64."""
    o, d, a, e = (np.asarray(v, dtype=np.float64).reshape(3) for v in (o, d, a, e))
    L = float(L)

    def f(st_):
        s, t = st_
        w = (o + s * d) - (a + t * e)
        return float(w @ w)

    ss, tt = np.meshgrid(np.linspace(0, L, n), np.linspace(0, 1, n), indexing="ij")
    w = (o + ss[..., None] * d) - (a + tt[..., None] * e)
    grid = (w * w).sum(-1)
    i, j = np.unravel_index(np.argmin(grid), grid.shape)
    res = minimize(f, [ss[i, j], tt[i, j]], method="L-BFGS-B", bounds=[(0, L), (0, 1)])
    return min(float(grid[i, j]), float(res.fun))


# --- analytic cases (the table in docs/geometry_notes.md)


def test_perpendicular_hit_and_miss():
    h = 0.5  # ray along +x at y = 0; bone along z at y = h
    a, b = (5.0, h, 0.0), (5.0, h, 2.0)
    d2 = dist2((0, 0, 1.0), (10, 0, 1.0), a, b)
    assert np.isclose(d2, h * h, atol=TOL2)
    assert d2 < (h + 1e-3) ** 2 and d2 > (h - 1e-3) ** 2


def test_cap_hit_beyond_segment_end():
    """A ray passing just above the top endpoint is a hit through the hemispherical cap."""
    a, b = (5.0, 0.0, 0.0), (5.0, 0.0, 2.0)
    d2 = dist2((0, 0, 2.05), (10, 0, 2.05), a, b)
    assert np.isclose(d2, 0.05**2, atol=TOL2)  # distance to the endpoint, not to the line
    assert d2 < 0.06**2 and d2 > 0.04**2


def test_parallel_ray_offset():
    a, b = (2.0, 0.3, 1.0), (8.0, 0.3, 1.0)  # bone along +x, ray along +x at 0.3 m
    d2 = dist2((0, 0, 1.0), (10, 0, 1.0), a, b)
    assert np.isclose(d2, 0.3**2, atol=TOL2)
    caps = caps_of([a], [b], [0.31])
    o, d, L = ray((0, 0, 1.0), (10, 0, 1.0))
    assert ray_hits_capsules(o, d, L, caps, 16)[0, 0]
    assert not ray_hits_capsules(o, d, L, caps_of([a], [b], [0.29]), 16)[0, 0]


def test_near_parallel_converging_ray():
    """Regression (hypothesis, 16 Sep): a ray converging on a bone at ~0.06 deg.

    `delta = C - B^2` is lost to float32 cancellation, so the kernel takes its parallel branch; if
    that branch just picked `s = 0` it would report the distance at the bone's *start* (19.5 mm)
    instead of the true minimum near its end (16.5 mm).
    """
    o = (-51.48046875, 0.0, 0.0)
    got = dist2(o, (-51.5, 19.0, 0.0), (-51.5, 0.0, 0.0), (-51.5, 3.0, 0.0))
    assert got == pytest.approx(2.705e-4, rel=0.02)


def test_parallel_non_overlapping():
    """Collinear but separated along the axis: the distance is endpoint to endpoint."""
    a, b = (12.0, 0.0, 1.0), (14.0, 0.0, 1.0)  # ray stops at x = 10
    assert np.isclose(dist2((0, 0, 1.0), (10, 0, 1.0), a, b), 4.0, atol=TOL2)


def test_zero_length_bone_is_sphere():
    a = (5.0, 0.4, 1.0)
    assert np.isclose(dist2((0, 0, 1.0), (10, 0, 1.0), a, a), 0.4**2, atol=TOL2)
    o, d, L = ray((0, 0, 1.0), (10, 0, 1.0))
    assert ray_hits_capsules(o, d, L, caps_of([a], [a], [0.45]), 16)[0, 0]
    assert not ray_hits_capsules(o, d, L, caps_of([a], [a], [0.35]), 16)[0, 0]


def test_origin_inside_capsule_hits():
    """The ball inside a defender's envelope (a tackle frame): a hit, flagged later by 3c."""
    o, d, L = ray((0, 0, 1.0), (10, 0, 1.0))
    caps = caps_of([(0.0, 0.05, 0.0)], [(0.0, 0.05, 2.0)], [0.2])
    assert ray_hits_capsules(o, d, L, caps, 16)[0, 0]


def test_capsule_behind_goal_misses():
    o, d, L = ray((0, 0, 1.0), (10, 0, 1.0))  # the ray stops at the goal plane x = 10
    caps = caps_of([(12.0, 0.0, 0.0)], [(12.0, 0.0, 2.0)], [0.2])
    assert not ray_hits_capsules(o, d, L, caps, 16)[0, 0]


def test_capsule_behind_ball_misses():
    o, d, L = ray((0, 0, 1.0), (10, 0, 1.0))
    caps = caps_of([(-3.0, 0.0, 0.0)], [(-3.0, 0.0, 2.0)], [0.2])
    assert not ray_hits_capsules(o, d, L, caps, 16)[0, 0]


def test_endpoint_symmetry():
    a, b = (5.0, 0.3, 0.2), (6.0, -0.4, 1.9)
    assert np.isclose(
        dist2((0, 0, 1.0), (10, 0, 1.0), a, b), dist2((0, 0, 1.0), (10, 0, 1.0), b, a)
    )


def test_zero_length_ray_raises():
    caps = caps_of([(1.0, 0.0, 0.0)], [(1.0, 0.0, 1.0)], [0.2])
    d = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="zero-length ray"):
        ray_hits_capsules(np.zeros(3), d, np.zeros(1), caps, 16)


def test_chunking_does_not_change_the_answer():
    rng = np.random.default_rng(3)
    targets = np.column_stack(
        [np.full(50, 10.0), rng.uniform(-3.66, 3.66, 50), rng.uniform(0.05, 2.44, 50)]
    )
    o, d, L = ray((0, 1.0, 0.11), targets)
    caps = caps_of(
        rng.uniform(-1, 1, (6, 3)) + np.array([5, 0, 1]),
        rng.uniform(-1, 1, (6, 3)) + np.array([5, 0, 1]),
        np.full(6, 0.1),
    )
    dense = ray_hits_capsules(o, d, L, caps, 4096)
    assert np.array_equal(dense, ray_hits_capsules(o, d, L, caps, 7))


# --- property tests

f32 = st.floats(min_value=-60.0, max_value=60.0, allow_nan=False, allow_infinity=False, width=32)
PROFILE = dict(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
# The 3b gate asks for 500 brute-force examples locally; CI runs 200 to stay under a minute.
BRUTE_EXAMPLES = 200 if os.environ.get("CI") else 500


@settings(max_examples=BRUTE_EXAMPLES, **PROFILE)
@given(
    o=st.tuples(f32, f32, f32),
    tgt=st.tuples(f32, f32, f32),
    a=st.tuples(f32, f32, f32),
    b=st.tuples(f32, f32, f32),
)
def test_matches_brute_force(o, tgt, a, b):
    o, tgt, a, b = (np.array(v, dtype=np.float32) for v in (o, tgt, a, b))
    length = float(np.linalg.norm(tgt - o))
    assume(length > 1e-2)
    d = ((tgt - o) / length).astype(np.float32)
    got = float(segment_segment_dist2(o, d[None], np.array([length]), a[None], (b - a)[None])[0, 0])
    want = brute_dist2(o, d, length, a, b - a)
    tol = TOL2 * max(1.0, want)
    assert got <= want + tol  # never worse than a dense search
    assert got >= want - tol  # never better than the true minimum


@settings(max_examples=200, **PROFILE)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    r=st.floats(min_value=0.02, max_value=0.5),
)
def test_rigid_invariance_kernel(seed, r):
    """Rotating and translating ray and capsule together changes neither distance nor hit."""
    rng = np.random.default_rng(seed)
    o = rng.uniform(-30, 30, 3).astype(np.float32)
    tgt = o + rng.uniform(-20, 20, 3).astype(np.float32)
    assume(np.linalg.norm(tgt - o) > 1.0)
    a = rng.uniform(-30, 30, 3).astype(np.float32)
    b = a + rng.uniform(-1, 1, 3).astype(np.float32)
    o1, d1, L1 = ray(o, tgt)
    caps = caps_of([a], [b], [r])
    base = segment_segment_dist2(o1, d1, L1, caps.a, caps.b - caps.a)

    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = (q * np.sign(np.linalg.det(q))).astype(np.float32)
    t = rng.uniform(-10, 10, 3).astype(np.float32)
    moved = caps.transform(R, t)
    o2, d2, L2 = ray(o @ R.T + t, tgt @ R.T + t)
    got = segment_segment_dist2(o2, d2, L2, moved.a, moved.b - moved.a)
    assert np.allclose(got, base, rtol=1e-4, atol=TOL2)
    assert np.array_equal(got < r * r, base < r * r) or abs(float(base) - r * r) < TOL2


@settings(max_examples=100, **PROFILE)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_dense_equals_sparse(seed):
    rng = np.random.default_rng(seed)
    o = np.array([rng.uniform(-40, 40), rng.uniform(-20, 20), 0.11], dtype=np.float32)
    targets = np.column_stack(
        [np.full(40, 52.0), rng.uniform(-3.66, 3.66, 40), rng.uniform(0.05, 2.4, 40)]
    ).astype(np.float32)
    o, d, L = ray(o, targets)
    n = 8
    a = rng.uniform([-40, -20, 0], [50, 20, 2], (n, 3)).astype(np.float32)
    caps = caps_of(
        a, a + rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32), rng.uniform(0.04, 0.2, n)
    )
    dense = ray_hits_capsules(o, d, L, caps, 4096)
    ri, ci = np.meshgrid(np.arange(40), np.arange(n), indexing="ij")
    sparse = ray_hits_pairs(o, d, L, caps, ri.ravel(), ci.ravel()).reshape(40, n)
    assert np.array_equal(dense, sparse)


# --- culling: both helpers must be conservative, never optimistic


class _Grid:
    """The slice of 3c's `GoalGrid` this module needs (see `raycast.GridSpec`)."""

    def __init__(self, x=52.0, w=7.32, h=2.44, nx=74, nz=25):
        self.corners = np.array(
            [[x, -w / 2, 0.0], [x, w / 2, 0.0], [x, w / 2, h], [x, -w / 2, h]], dtype=np.float32
        )
        self.nx, self.nz = nx, nz
        self.centres = np.array(
            [
                [x, -w / 2 + (ix + 0.5) * w / nx, (iz + 0.5) * h / nz]
                for iz in range(nz)
                for ix in range(nx)
            ],
            dtype=np.float32,
        )


def _scene(rng, n_caps=10):
    grid = _Grid()
    o = np.array([rng.uniform(20, 45), rng.uniform(-18, 18), 0.11], dtype=np.float32)
    a = rng.uniform([20, -20, 0.0], [52, 20, 1.9], (n_caps, 3)).astype(np.float32)
    caps = caps_of(
        a,
        a + rng.uniform(-0.6, 0.6, (n_caps, 3)).astype(np.float32),
        rng.uniform(0.04, 0.2, n_caps),
    )
    o, d, L = ray(o, grid.centres)
    return grid, o, d, L, caps


@settings(max_examples=120, **PROFILE)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_cone_cull_is_conservative(seed):
    rng = np.random.default_rng(seed)
    grid, o, d, L, caps = _scene(rng)
    hits = ray_hits_capsules(o, d, L, caps, 4096).any(axis=0)  # (N,) per capsule
    keep = cone_cull(o, grid.corners, *caps.capsule_bounds())
    assert keep[hits].all()


def test_cone_cull_drops_the_obvious():
    grid = _Grid()
    o = np.array([30.0, 0.0, 0.11], dtype=np.float32)
    centres = np.array([[40.0, 0.0, 1.0], [40.0, 25.0, 1.0], [10.0, 0.0, 1.0], [60.0, 0.0, 1.0]])
    keep = cone_cull(o, grid.corners, centres, np.full(4, 0.5, dtype=np.float32))
    assert keep.tolist() == [True, False, False, False]  # in cone, wide, behind, beyond the goal


@settings(max_examples=120, **PROFILE)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_cell_ranges_cover_hits(seed):
    rng = np.random.default_rng(seed)
    grid, o, d, L, caps = _scene(rng)
    dense = ray_hits_capsules(o, d, L, caps, 4096)
    ranges = capsule_cell_ranges(o, caps, grid)
    ri, ci = np.nonzero(dense)
    ix, iz = ri % grid.nx, ri // grid.nx
    ix0, ix1, iz0, iz1 = (ranges[ci, k] for k in range(4))
    assert ((ix >= ix0) & (ix <= ix1) & (iz >= iz0) & (iz <= iz1)).all()


def test_cell_ranges_cull_something():
    """A single small capsule beside the ball-goal line covers only a few cells, not the grid."""
    grid = _Grid()
    o = np.array([30.0, 0.0, 0.11], dtype=np.float32)
    caps = caps_of([(40.0, 0.0, 0.8)], [(40.0, 0.0, 1.6)], [0.14])
    ix0, ix1, iz0, iz1 = capsule_cell_ranges(o, caps, grid)[0]
    n_cells = (ix1 - ix0 + 1) * (iz1 - iz0 + 1)
    assert 0 < n_cells < 0.1 * grid.nx * grid.nz


def test_cell_ranges_empty_behind_the_ball():
    grid = _Grid()
    o = np.array([30.0, 0.0, 0.11], dtype=np.float32)
    caps = caps_of([(10.0, 0.0, 0.8)], [(10.0, 0.0, 1.6)], [0.14])
    ix0, ix1, iz0, iz1 = capsule_cell_ranges(o, caps, grid)[0]
    assert ix0 > ix1 and iz0 > iz1


def test_cell_ranges_full_when_the_ball_is_inside():
    grid = _Grid()
    o = np.array([30.0, 0.0, 1.0], dtype=np.float32)
    caps = caps_of([(30.0, 0.0, 0.8)], [(30.0, 0.0, 1.6)], [0.3])
    assert capsule_cell_ranges(o, caps, grid)[0].tolist() == [0, grid.nx - 1, 0, grid.nz - 1]


def test_pairs_validates_its_index_arrays():
    grid = _Grid()
    o, d, L = ray((30.0, 0.0, 0.11), grid.centres[:4])
    caps = caps_of([(40.0, 0.0, 0.8)], [(40.0, 0.0, 1.6)], [0.14])
    with pytest.raises(ValueError, match="differ in length"):
        ray_hits_pairs(o, d, L, caps, np.array([0, 1]), np.array([0]))


def test_no_float64():
    grid = _Grid()
    o, d, L = ray((30.0, 0.0, 0.11), grid.centres[:16])
    caps = caps_of([(40.0, 0.0, 0.8)], [(40.0, 0.0, 1.6)], [0.14])
    assert segment_segment_dist2(o, d, L, caps.a, caps.b - caps.a).dtype == np.float32
    assert ray_hits_capsules(o, d, L, caps, 8).dtype == np.bool_
    assert ray_hits_pairs(o, d, L, caps, np.zeros(3, int), np.zeros(3, int)).dtype == np.bool_
    assert capsule_cell_ranges(o, caps, grid).dtype == np.int32
    assert cone_cull(o, grid.corners, *caps.capsule_bounds()).dtype == np.bool_
