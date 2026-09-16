"""The five Phase 3 acceptance criteria (high-level plan §Phase 3).

If any of these fails, nothing downstream is trustworthy and nothing downstream can detect it, so
they are written against analytic answers rather than against previous outputs of this code.
"""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pose_synth import KP_NAMES, walk

from bodyshadow.geometry.capsules import CapsuleSet, capsules_from_keypoints
from bodyshadow.geometry.frames import GoalFrame, random_rigid
from bodyshadow.geometry.goal import goal_grid, solid_angle_weights
from bodyshadow.geometry.occlusion import occlusion_frame

KPI = {n: i for i, n in enumerate(KP_NAMES)}
PITCH_LENGTH = 105.0
GOAL_X = PITCH_LENGTH / 2


def sphere(centre, r: float) -> CapsuleSet:
    c = np.asarray(centre, dtype=np.float32).reshape(1, 3)
    return CapsuleSet(
        a=c,
        b=c.copy(),
        r=np.float32([r]),
        owner=np.zeros(1, np.int32),
        seg=np.zeros(1, np.int8),
        n_owners=1,
        usable=np.ones(1, bool),
    )


def body_at(x: float, y: float) -> np.ndarray:
    kp = walk(1, players=1)[0]
    kp[0, :, 0] += x - kp[0, KPI["midHip"], 0]
    kp[0, :, 1] += y - kp[0, KPI["midHip"], 1]
    return kp


# --- 1. A sphere reproduces the analytic solid angle to within grid resolution


def _boundary_weight(ball, grid, centre_xy, r_sil) -> float:
    """Total weight of cells whose centre is within half a cell diagonal of the silhouette edge.

    That band is exactly the set of cells the grid cannot resolve: each may fall on either side of
    the true circle, so it bounds the discretisation error of the blocked solid angle.
    """
    w = solid_angle_weights(ball, grid)
    du = np.linalg.norm(grid.corners[1] - grid.corners[0]) / grid.nx
    dv = np.linalg.norm(grid.corners[3] - grid.corners[0]) / grid.nz
    half_diag = 0.5 * float(np.hypot(du, dv))
    d = np.linalg.norm(grid.centres[:, 1:] - np.asarray(centre_xy, dtype=np.float32), axis=1)
    return float(w[np.abs(d - r_sil) <= half_diag].sum())


@pytest.mark.parametrize("d", [3.0, 6.0, 10.0])
def test_sphere_solid_angle(tmp_cfg, d):
    """Criterion 1: blocked solid angle = 2*pi*(1 - cos(arcsin(r/d))) to within grid resolution."""
    r = 0.2
    goal = GoalFrame.canonical(tmp_cfg, PITCH_LENGTH)
    grid = goal_grid(
        goal, *(int(tmp_cfg.geometry.goal_grid.nx), int(tmp_cfg.geometry.goal_grid.nz))
    )
    ball = np.array([GOAL_X - 12.0, 0.0, goal.centre[2]], dtype=np.float32)  # on the goal axis
    caps = sphere([ball[0] + d, 0.0, ball[2]], r)

    res = occlusion_frame(ball, caps, grid, tmp_cfg)
    exact = 2 * np.pi * (1 - np.cos(np.arcsin(r / d)))
    r_sil = (GOAL_X - ball[0]) * np.tan(np.arcsin(r / d))  # silhouette radius on the goal plane
    tol = _boundary_weight(ball, grid, (0.0, goal.centre[2]), r_sil)

    assert abs(float(res.blocked_sr[0]) - exact) <= tol
    fine = goal_grid(goal, 4 * grid.nx, 4 * grid.nz)
    err_fine = abs(float(occlusion_frame(ball, caps, fine, tmp_cfg).blocked_sr[0]) - exact)
    assert err_fine <= abs(float(res.blocked_sr[0]) - exact) + 1e-9  # refining does not get worse
    assert err_fine <= _boundary_weight(ball, fine, (0.0, goal.centre[2]), r_sil)


# --- 2. Rigid invariance of the whole scene


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_rigid_rotation_invariance(tmp_cfg, seed):
    """Criterion 2: rotating ball + body + goal together leaves Omega unchanged."""
    rng = np.random.default_rng(seed)
    nx, nz = 40, 14
    goal = GoalFrame.canonical(tmp_cfg, PITCH_LENGTH)
    grid = goal_grid(goal, nx, nz)
    ball = np.array([GOAL_X - 16.0, rng.uniform(-8, 8), 0.11], dtype=np.float32)
    kp = body_at(rng.uniform(GOAL_X - 12, GOAL_X - 2), rng.uniform(-3, 3))
    caps, _ = capsules_from_keypoints(kp, KP_NAMES, tmp_cfg)
    base = occlusion_frame(ball, caps, grid, tmp_cfg)

    R, t = random_rigid(rng)
    moved_grid = goal_grid(goal.transform(R, t), nx, nz)
    got = occlusion_frame(ball @ R.T + t, caps.transform(R, t), moved_grid, tmp_cfg)

    w = solid_angle_weights(ball, grid)
    tol = float(w.max() / w.sum())  # at most one boundary cell may flip under float32 rounding
    assert abs(float(got.omega[0]) - float(base.omega[0])) <= tol


# --- 3. Monotone as a body moves onto the ball-goal line


def _sweep(cfg, grid, ball, bodies) -> np.ndarray:
    return np.array([float(occlusion_frame(ball, caps, grid, cfg).omega[0]) for caps in bodies])


def _column_weight(ball, grid) -> float:
    """The largest quantum by which an upright silhouette's covered cell set can change.

    A standing body projects to a vertical strip, so refining or shifting it adds or drops whole
    *columns* of cells, not single cells: the honest discretisation bound for the monotonicity
    criterion is one column's weight (~1.4 % of the goal at the default 74 x 25 grid).
    """
    w = solid_angle_weights(ball, grid)
    per_column = np.bincount(grid.ix, weights=w, minlength=grid.nx)
    return float(per_column.max() / w.sum())


@pytest.mark.parametrize("nx,nz,factor", [(74, 25, 1.0), (148, 50, 0.7)])
def test_monotone_onto_line(tmp_cfg, nx, nz, factor):
    """Criterion 3: Omega is non-decreasing as the body slides onto the ball-goal line.

    The body keeps its distance along the line and moves only laterally, from 4 m off it to on it,
    in 5 cm steps. It starts with the silhouette entirely outside the mouth (Omega = 0) and ends
    squarely in front. Departures from monotonicity are bounded by one grid column (see
    `_column_weight`) and must shrink when the grid is refined — which is what identifies them as
    discretisation rather than a modelling error.
    """
    goal = GoalFrame.canonical(tmp_cfg, PITCH_LENGTH)
    grid = goal_grid(goal, nx, nz)
    ball = np.array([GOAL_X - 16.0, 0.0, 0.11], dtype=np.float32)
    bodies = [
        capsules_from_keypoints(body_at(GOAL_X - 6.0, float(y)), KP_NAMES, tmp_cfg)[0]
        for y in np.arange(4.0, -0.001, -0.05)
    ]
    omegas = _sweep(tmp_cfg, grid, ball, bodies)
    worst_drop = float(np.diff(omegas).min())

    assert worst_drop >= -_column_weight(ball, grid) * factor
    assert omegas[0] == 0.0 and omegas[-1] > 0.05
    assert omegas[-5:].mean() > omegas[:5].mean()


# --- 4. Weighted vs unweighted: the bias is measurable and signed


BIAS_ANGLES = [0.0, 8.0, 15.0, 22.0, 28.0]


@pytest.mark.parametrize("y_ball", BIAS_ANGLES)
def test_weighting_bias_quantified(tmp_cfg, y_ball, record_property):
    """Criterion 4: uniform weighting overcounts the far post and undercounts the near post."""
    goal = GoalFrame.canonical(tmp_cfg, PITCH_LENGTH)
    grid = goal_grid(goal, 74, 25)
    ball = np.array([GOAL_X - 16.0, y_ball, 0.11], dtype=np.float32)
    half = goal.width / 4  # centre of each half of the mouth

    out = {}
    for side, y_goal in (
        ("near", np.sign(y_ball or 1.0) * half),
        ("far", -np.sign(y_ball or 1.0) * half),
    ):
        target = np.array([GOAL_X, y_goal, goal.centre[2]], dtype=np.float32)
        centre = ball + 0.5 * (
            target - ball
        )  # halfway: a 0.62 m sphere covers about half the mouth
        res = occlusion_frame(ball, sphere(centre, 0.62), grid, tmp_cfg, keep_hits=True)
        bias = float(res.omega_uniform[0] / res.omega[0] - 1.0)
        out[side] = bias
        record_property(f"bias_{side}_y{y_ball:g}", round(bias, 4))
        assert res.omega[0] > 0.05  # the sphere really does cover a chunk of that half

    if y_ball == 0.0:
        assert abs(out["near"]) < 0.05 and abs(out["far"]) < 0.05  # symmetric ball: no side bias
    else:
        assert out["far"] > 0.05  # unweighted overcounts a body covering the far post
        assert out["near"] < 0.0  # and undercounts one covering the near post
        assert out["far"] > out["near"]


# --- 5. Throughput


@pytest.mark.bench
def test_throughput(tmp_cfg, record_property):
    """Criterion 5: >= 5,000 defender-frames/second on the realistic workload.

    Excluded from the default test run (`-m "not bench"`); `make bench` runs it. The benchmark
    falls back to synthetic frames when no `pose_clean` table is present, as it is in CI.
    """
    from scripts.bench_occlusion import benchmark

    rows = {row["workload"]: row for row in benchmark(tmp_cfg, n_frames=300)}
    for name, row in rows.items():
        record_property(f"{name}_defender_frames_per_s", row["defender_frames_per_s"])
    floor = int(tmp_cfg.geometry.benchmark_min_defender_frames_per_s)
    assert rows["realistic"]["defender_frames_per_s"] >= floor
    assert rows["worst_case"]["cull_rate"] == 0.0  # the worst case really does defeat the cull
