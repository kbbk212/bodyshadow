"""Phase 5a: aim prior — normalised, symmetric, post-heavy, uniform limit = solid-angle share."""

import numpy as np

from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import goal_grid, solid_angle_weights
from bodyshadow.value.aim import aim_prior, goal_local, placement


def setup(cfg, ball=(41.5, 0.0, 0.11)):
    goal = GoalFrame.canonical(cfg, 105.0)
    grid = goal_grid(goal, 74, 25)
    w = solid_angle_weights(np.array(ball, dtype=np.float32), grid)
    return grid, w


def prior(cfg, **over):
    return {**cfg.geometry.aim_prior.to_dict(), **over}


def test_normalised(tmp_cfg):
    grid, w = setup(tmp_cfg)
    q = aim_prior(placement(grid, prior(tmp_cfg)), w)
    assert q.dtype == np.float32
    assert abs(float(q.sum()) - 1.0) < 1e-5
    assert (q >= 0).all()


def test_symmetric_for_central_ball(tmp_cfg):
    grid, w = setup(tmp_cfg)
    q = aim_prior(placement(grid, prior(tmp_cfg)), w).reshape(grid.nz, grid.nx)
    np.testing.assert_allclose(q, q[:, ::-1], rtol=1e-4)


def test_post_weight_one_concentrates_at_posts(tmp_cfg):
    grid, w = setup(tmp_cfg)
    y, _, width, _ = goal_local(grid)
    q = aim_prior(placement(grid, prior(tmp_cfg, post_weight=1.0, low_bias=0.0)), w)
    near_post = np.abs(y) > 0.5 * width - 1.5
    centre = np.abs(y) < 1.0
    assert q[near_post].sum() / near_post.sum() > 3 * q[centre].sum() / centre.sum()


def test_low_bias_puts_mass_low(tmp_cfg):
    grid, w = setup(tmp_cfg)
    _, z, _, height = goal_local(grid)
    q = aim_prior(placement(grid, prior(tmp_cfg, post_weight=0.0, low_bias=1.0)), w)
    assert q[z < 0.5 * height].sum() > 0.75


def test_uniform_limit_equals_solid_angle_share(tmp_cfg):
    grid, w = setup(tmp_cfg, ball=(30.0, 12.0, 0.4))
    q = aim_prior(placement(grid, prior(tmp_cfg, post_weight=0.0, low_bias=0.0)), w)
    np.testing.assert_allclose(q, w / w.sum(), rtol=1e-5)
