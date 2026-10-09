"""Phase 5a: V is bounded, monotone in blocking, equals base on an empty scene; base anchors."""

import numpy as np
import pytest

from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.value.shot_value import aim_weighted_occlusion, location_base, shot_value

RNG = np.random.default_rng(5)


def q_s(n=200):
    q = RNG.random(n)
    return q / q.sum(), RNG.random(n) * 0.8


def test_bounds():
    q, s = q_s()
    for _ in range(20):
        h = RNG.random(q.size) < 0.3
        v = shot_value(0.3, q, h, s)
        assert 0.0 <= v <= 0.3


def test_monotone_in_blocking():
    q, s = q_s()
    h = np.zeros(q.size, dtype=bool)
    previous = shot_value(0.25, q, h, s)
    for i in RNG.permutation(q.size)[:50]:
        h[i] = True
        v = shot_value(0.25, q, h, s)
        assert v <= previous + 1e-12
        previous = v


def test_empty_scene_equals_base():
    q, _ = q_s()
    assert shot_value(0.2, q, np.zeros(q.size, bool), np.zeros(q.size)) == pytest.approx(0.2)
    assert aim_weighted_occlusion(q, np.zeros(q.size, bool)) == 0.0
    assert aim_weighted_occlusion(q, np.ones(q.size, bool)) == pytest.approx(1.0)


def test_base_anchor_values(tmp_cfg):
    goal = GoalFrame.canonical(tmp_cfg, 105.0)
    value = tmp_cfg.value
    x_goal = float(goal.centre[0])
    spot = location_base(np.array([x_goal - 11.0, 0.0, 0.11]), goal, value)
    far = location_base(np.array([x_goal - 30.0, 0.0, 0.11]), goal, value)
    assert spot == pytest.approx(0.27, abs=0.01)
    assert far == pytest.approx(0.02, abs=0.01)


def test_base_zero_out_of_range(tmp_cfg):
    goal = GoalFrame.canonical(tmp_cfg, 105.0)
    x_goal = float(goal.centre[0])
    assert location_base(np.array([x_goal + 1.0, 0.0, 0.1]), goal, tmp_cfg.value) == 0.0
    beyond = x_goal - float(tmp_cfg.value.max_shot_distance_m) - 0.5
    assert location_base(np.array([beyond, 0.0, 0.1]), goal, tmp_cfg.value) == 0.0


def test_base_falls_off_with_angle(tmp_cfg):
    goal = GoalFrame.canonical(tmp_cfg, 105.0)
    x_goal = float(goal.centre[0])
    central = location_base(np.array([x_goal - 12.0, 0.0, 0.1]), goal, tmp_cfg.value)
    wide = location_base(np.array([x_goal - 3.0, 11.6, 0.1]), goal, tmp_cfg.value)
    assert wide < central
