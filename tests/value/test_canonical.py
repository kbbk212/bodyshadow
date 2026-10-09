"""Phase 5a: canonical stance — proportions, facing, provider names, capsules, a sane Omega."""

import numpy as np
import pytest
from pose_synth import KP_NAMES

from bodyshadow.geometry.capsules import capsules_from_keypoints
from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import goal_grid
from bodyshadow.geometry.occlusion import occlusion_frame
from bodyshadow.value.canonical import canonical_facing, canonical_keypoints

KPI = {n: i for i, n in enumerate(KP_NAMES)}


def body(cfg, xy=(40.0, 0.0), facing=(1.0, 0.0), height=None):
    stance = cfg.anthropometry.canonical_stance
    return canonical_keypoints(np.array([xy]), np.array([facing]), KP_NAMES, stance, height)[0]


def test_height_and_proportions(tmp_cfg):
    stance = tmp_cfg.anthropometry.canonical_stance
    kp = body(tmp_cfg)
    h = stance.height_m
    assert kp[KPI["neck"], 2] == pytest.approx(stance.fractions["neck"] * h, abs=1e-5)
    assert kp[KPI["midHip"], 2] == pytest.approx(stance.fractions["hip"] * h, abs=1e-5)
    width = np.linalg.norm(kp[KPI["lShoulder"]] - kp[KPI["rShoulder"]])
    assert width == pytest.approx(stance.shoulder_width_m, abs=1e-5)
    # the head capsule's top (ear midpoint + radius) lands near the stated height
    head_r = tmp_cfg.anthropometry.segments["head"][2]
    assert kp[KPI["lEar"], 2] + head_r == pytest.approx(h, abs=0.05)
    np.testing.assert_allclose(kp[KPI["midHip"], :2], [40.0, 0.0], atol=1e-5)


def test_size_matched_scales_whole_body(tmp_cfg):
    small, tall = body(tmp_cfg, height=1.62), body(tmp_cfg, height=1.98)
    ratio = tall[KPI["neck"], 2] / small[KPI["neck"], 2]
    assert ratio == pytest.approx(1.98 / 1.62, rel=1e-5)
    w_small = np.linalg.norm(small[KPI["lHip"]] - small[KPI["rHip"]])
    w_tall = np.linalg.norm(tall[KPI["lHip"]] - tall[KPI["rHip"]])
    assert w_tall / w_small == pytest.approx(1.98 / 1.62, rel=1e-5)


def test_faces_ball(tmp_cfg):
    goal = GoalFrame.canonical(tmp_cfg, 105.0)
    pos = np.array([[40.0, 2.0]])
    ball = np.array([35.0, 7.0, 0.11])
    f = canonical_facing(pos, ball, goal, "ball")
    kp = body(tmp_cfg, xy=pos[0], facing=f[0])
    nose_dir = kp[KPI["nose"], :2] - kp[KPI["neck"], :2]
    np.testing.assert_allclose(nose_dir / np.linalg.norm(nose_dir), f[0], atol=1e-5)
    # left hip is on the left: (lHip - rHip) x up points along the facing (3a's convention)
    lr = kp[KPI["lHip"]] - kp[KPI["rHip"]]
    assert np.cross(lr, [0, 0, 1])[:2] @ f[0] > 0
    np.testing.assert_allclose(canonical_facing(pos, ball, goal, "goal_line_normal")[0], [-1, 0])


def test_names_match_pose_schema(tmp_cfg):
    kp = body(tmp_cfg)
    assert kp.shape == (len(KP_NAMES), 3)
    assert np.isfinite(kp).all()
    with pytest.raises(KeyError):
        canonical_keypoints(
            np.zeros((1, 2)), np.array([[1.0, 0]]), (*KP_NAMES, "lEye"),
            tmp_cfg.anthropometry.canonical_stance,
        )  # fmt: skip


def test_builds_capsules_without_missing_segments(tmp_cfg):
    caps, missing = capsules_from_keypoints(body(tmp_cfg)[None], KP_NAMES, tmp_cfg)
    assert not missing.any()
    assert caps.usable.all()
    assert caps.a.shape[0] == len(tmp_cfg.anthropometry.segments)
    assert (caps.a[:, 2] >= 0).all() and (caps.b[:, 2] >= 0).all()


def test_canonical_omega_reasonable(tmp_cfg):
    """Ball on the penalty spot, canonical body halfway to goal on the ball-goal line.

    By hand: the goal subtends ~0.148 sr from 11 m; the cone's top at 5.5 m is ~1.3 m up, so the
    legs and lower torso of a ~0.4-0.5 m wide body block roughly 0.4-0.6 m^2 at 5.5 m, i.e.
    0.013-0.020 sr: Omega between 0.06 and 0.16.
    """
    goal = GoalFrame.canonical(tmp_cfg, 105.0)
    grid = goal_grid(goal, 74, 25)
    x_goal = float(goal.centre[0])
    ball = np.array([x_goal - 11.0, 0.0, 0.11], dtype=np.float32)
    kp = body(tmp_cfg, xy=(x_goal - 5.5, 0.0), facing=(-1.0, 0.0))
    caps, _ = capsules_from_keypoints(kp[None], KP_NAMES, tmp_cfg)
    omega = float(occlusion_frame(ball, caps, grid, tmp_cfg).omega[0])
    assert 0.06 < omega < 0.16
