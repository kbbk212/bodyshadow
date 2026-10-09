"""Phase 5a: keeper coverage peaks at the keeper's projection and magnifies off the line."""

import numpy as np

from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import goal_grid
from bodyshadow.value.keeper import keeper_coverage

BALL = np.array([36.5, 4.0, 0.11], dtype=np.float32)  # 16 m out, 4 m left of centre


def setup(cfg):
    goal = GoalFrame.canonical(cfg, 105.0)
    return goal, goal_grid(goal, 74, 25), cfg.value.keeper.to_dict()


def test_coverage_peaks_at_projection(tmp_cfg):
    goal, grid, p = setup(tmp_cfg)
    keeper = np.array([50.5, 1.0])  # 2 m off the line, toward the ball side
    s = keeper_coverage(grid, BALL, keeper, p)
    assert abs(float(s.max()) - p["s_max"]) < 0.02
    k = np.array([keeper[0], keeper[1], p["reach_height_m"]])
    t = (goal.centre[0] - BALL[0]) / (k[0] - BALL[0])
    proj = BALL + t * (k - BALL)
    nearest = np.argmin(np.linalg.norm(grid.centres - proj, axis=1))
    assert s[nearest] == s.max()


def test_off_the_line_covers_more(tmp_cfg):
    _, grid, p = setup(tmp_cfg)
    on_line = keeper_coverage(grid, BALL, np.array([52.4, 0.0]), p)
    off_line = keeper_coverage(grid, BALL, np.array([46.0, 2.5]), p)
    assert off_line.sum() > 1.5 * on_line.sum()


def test_no_keeper_zero(tmp_cfg):
    _, grid, p = setup(tmp_cfg)
    assert not keeper_coverage(grid, BALL, None, p).any()
    assert not keeper_coverage(grid, BALL, np.array([np.nan, 0.0]), p).any()


def test_keeper_behind_ball_covers_nothing(tmp_cfg):
    _, grid, p = setup(tmp_cfg)
    assert not keeper_coverage(grid, BALL, np.array([30.0, 4.0]), p).any()
