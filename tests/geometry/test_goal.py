"""Phase 3c: the goal grid and the solid-angle weights (tested against the exact rectangle)."""

import numpy as np
import pytest

from bodyshadow.geometry.frames import GoalFrame, random_rigid
from bodyshadow.geometry.goal import goal_grid, rectangle_solid_angle, solid_angle_weights

BALLS = [
    (36.0, 0.0, 0.11),  # central, 16 m out
    (36.0, 15.0, 0.11),  # wide
    (46.0, -20.0, 0.11),  # very wide, close to the byline
    (10.0, 5.0, 1.8),  # far, lofted
    (50.0, 2.0, 0.5),  # almost on the goal line
]


def grid_of(tmp_cfg, nx=74, nz=25, length=105.0):
    goal = GoalFrame.canonical(tmp_cfg, length)
    return goal, goal_grid(goal, nx, nz)


def test_grid_shape_and_area(tmp_cfg):
    goal, grid = grid_of(tmp_cfg)
    assert grid.centres.shape == (74 * 25, 3)
    assert grid.n_cells == 74 * 25
    assert np.isclose(grid.cell_area * grid.n_cells, goal.width * goal.height)
    assert np.allclose(grid.centres[:, 0], goal.centre[0])  # all on the goal plane
    assert grid.centres[:, 1].min() > -goal.width / 2 and grid.centres[:, 1].max() < goal.width / 2
    assert grid.centres[:, 2].min() > 0 and grid.centres[:, 2].max() < goal.height
    assert np.array_equal(grid.centres[grid.iz * grid.nx + grid.ix], grid.centres)  # row-major
    assert grid.centres.dtype == np.float32 and grid.corners.dtype == np.float32


def test_grid_corners_match_the_gridspec_contract(tmp_cfg):
    goal, grid = grid_of(tmp_cfg)
    c = grid.corners
    assert np.isclose(np.linalg.norm(c[1] - c[0]), goal.width)
    assert np.isclose(np.linalg.norm(c[3] - c[0]), goal.height)
    first = grid.centres[0]  # cell (ix, iz) = (0, 0) sits half a cell in from corner 0
    step = (c[1] - c[0]) / grid.nx / 2 + (c[3] - c[0]) / grid.nz / 2
    assert np.allclose(first, c[0] + step, atol=1e-5)


def test_grid_rejects_empty(tmp_cfg):
    goal, _ = grid_of(tmp_cfg)
    with pytest.raises(ValueError, match="at least 1 x 1"):
        goal_grid(goal, 0, 25)


@pytest.mark.parametrize("ball", BALLS)
def test_weights_sum_to_exact_rectangle_solid_angle(tmp_cfg, ball):
    goal, grid = grid_of(tmp_cfg)
    o = np.array(ball, dtype=np.float32)
    exact = rectangle_solid_angle(o, goal)
    got = float(solid_angle_weights(o, grid).sum())
    assert abs(got - exact) / exact < 5e-3


@pytest.mark.parametrize("ball", BALLS)
def test_weight_error_halves_when_the_grid_doubles(tmp_cfg, ball):
    """Convergence, not just closeness: the midpoint rule is second order in the cell size."""
    goal, coarse = grid_of(tmp_cfg, nx=18, nz=6)
    fine = goal_grid(goal, 36, 12)
    o = np.array(ball, dtype=np.float32)
    exact = rectangle_solid_angle(o, goal)
    e_coarse = abs(float(solid_angle_weights(o, coarse).sum()) - exact)
    e_fine = abs(float(solid_angle_weights(o, fine).sum()) - exact)
    assert e_fine <= 0.5 * e_coarse + 1e-9


def test_weights_are_larger_for_near_cells(tmp_cfg):
    """From a wide ball, near-post cells subtend more than far-post cells of the same area."""
    _, grid = grid_of(tmp_cfg)
    o = np.array([36.0, 15.0, 0.11], dtype=np.float32)
    w = solid_angle_weights(o, grid)
    y = grid.centres[:, 1]  # selected by coordinate, not by ix: `across` points along -y
    near = w[y > 3.0].mean()  # the ball's side of the goal
    far = w[y < -3.0].mean()
    assert near / far > 1.5  # measured 1.8 at this ball position


def test_rectangle_solid_angle_matches_a_known_case(tmp_cfg):
    """A square of side 2h centred on the axis at distance h subtends 2*pi/3 steradians."""
    h = 3.0
    goal = GoalFrame(
        centre=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        normal=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        up=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        width=2 * h,
        height=2 * h,
    )
    o = np.array([-h, 0.0, 0.0], dtype=np.float32)
    assert np.isclose(rectangle_solid_angle(o, goal), 2 * np.pi / 3, rtol=1e-6)


def test_rectangle_solid_angle_rejects_a_ball_in_the_plane(tmp_cfg):
    goal, _ = grid_of(tmp_cfg)
    with pytest.raises(ValueError, match="goal plane"):
        rectangle_solid_angle(goal.centre, goal)


def test_grid_and_weights_are_rigid_invariant(tmp_cfg):
    goal, grid = grid_of(tmp_cfg, nx=20, nz=8)
    o = np.array([36.0, 8.0, 0.11], dtype=np.float32)
    rng = np.random.default_rng(7)
    for _ in range(5):
        R, t = random_rigid(rng)
        moved = goal.transform(R, t)
        w = solid_angle_weights(o @ R.T + t, goal_grid(moved, 20, 8))
        assert np.allclose(w, solid_angle_weights(o, grid), rtol=1e-4, atol=1e-9)
        assert np.isclose(rectangle_solid_angle(o @ R.T + t, moved), rectangle_solid_angle(o, goal))


def test_goal_frame_uses_the_match_pitch_length(tmp_cfg):
    assert GoalFrame.canonical(tmp_cfg, 104.0).centre[0] == pytest.approx(52.0)
    assert GoalFrame.canonical(tmp_cfg).centre[0] == pytest.approx(tmp_cfg.pitch.length_m / 2)
    goal = GoalFrame.canonical(tmp_cfg, 106.0)
    assert np.allclose(goal.across, [0.0, -1.0, 0.0])  # right-handed with up and the normal
