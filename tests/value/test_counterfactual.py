"""Phase 5b: the per-frame counterfactual and the hits store that replays it."""

import numpy as np
import pytest
from pose_synth import KP_NAMES

from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import goal_grid, solid_angle_weights
from bodyshadow.value.aim import aim_prior, placement
from bodyshadow.value.canonical import canonical_facing, canonical_keypoints
from bodyshadow.value.counterfactual import counterfactual_frame
from bodyshadow.value.hits_store import ChunkBuilder, read_chunk, recompute_dv, write_chunk
from bodyshadow.value.keeper import keeper_coverage
from bodyshadow.value.shot_value import location_base

KPI = {n: i for i, n in enumerate(KP_NAMES)}
NO_FILLERS = np.zeros((0, 2), np.float32)


class Scene:
    def __init__(self, cfg, ball_out=11.0, ball_z=0.11):
        self.cfg = cfg
        self.goal = GoalFrame.canonical(cfg, 105.0)
        self.grid = goal_grid(self.goal, 74, 25)
        self.m = placement(self.grid, cfg.geometry.aim_prior)
        self.xg = float(self.goal.centre[0])
        self.ball = np.array([self.xg - ball_out, 0.0, ball_z], np.float32)
        self.keeper = np.array([self.xg - 1.0, 0.0])

    def canonical(self, xy, height=None):
        xy = np.atleast_2d(np.asarray(xy, np.float32))
        stance = self.cfg.anthropometry.canonical_stance
        face = canonical_facing(xy, self.ball, self.goal, str(stance.facing))
        return canonical_keypoints(xy, face, KP_NAMES, stance, height)

    def run(self, kp, xy, heights=None, fillers=NO_FILLERS, scale=None):
        D = kp.shape[0]
        heights = np.full(D, 1.80, np.float32) if heights is None else heights
        scale = np.ones(D, np.float32) if scale is None else scale
        return counterfactual_frame(
            self.ball, kp, KP_NAMES, np.asarray(xy, np.float32), scale, heights, fillers,
            self.keeper, self.goal, self.grid, self.m, self.cfg,
        )  # fmt: skip


def test_outside_shooting_zone_is_none(tmp_cfg):
    sc = Scene(tmp_cfg, ball_out=40.0)
    assert sc.run(sc.canonical([sc.xg - 20, 0]), [[sc.xg - 20, 0]]) is None


def test_canonical_equals_measured_gives_zero_dv(tmp_cfg):
    sc = Scene(tmp_cfg)
    xy = np.array([[sc.xg - 5.0, 0.4], [sc.xg - 3.0, -1.5]], np.float32)
    res = sc.run(sc.canonical(xy), xy)
    np.testing.assert_allclose(res.dV, 0.0, atol=1e-7)
    np.testing.assert_allclose(res.dV_size, 0.0, atol=1e-7)
    np.testing.assert_allclose(res.dOmega_q, 0.0, atol=1e-7)
    np.testing.assert_allclose(res.dOmega_sr, 0.0, atol=1e-7)
    assert res.V_meas < res.base  # the bodies and the keeper do take something away


def test_teammate_fully_shadowing_gives_zero_dv(tmp_cfg):
    """A teammate's torso half a metre in front of a chest-high ball hides `d` completely."""
    sc = Scene(tmp_cfg, ball_z=1.0)
    d_xy = np.array([sc.xg - 3.0, 0.0], np.float32)
    d_kp = sc.canonical(d_xy)[0]
    d_kp[KPI["lWrist"], :] = d_kp[KPI["lShoulder"]] + [0.0, 0.25, 0.0]  # any pose will do
    mate_xy = np.array([sc.ball[0] + 0.5, 0.0], np.float32)
    kp = np.stack([d_kp, sc.canonical(mate_xy)[0]])
    res = sc.run(kp, np.stack([d_xy, mate_xy]))
    # precondition: every cell d blocks, measured or canonical, the teammate blocks too
    assert not (res.H[:, 0] & ~res.H[:, 1]).any()
    assert not (res.G[:, 0] & ~res.H[:, 1]).any()
    assert res.H[:, 0].any()
    assert res.dV[0] == pytest.approx(0.0, abs=1e-9)
    assert res.dOmega_q[0] == pytest.approx(0.0, abs=1e-9)
    assert res.dOmega_sr[0] != 0.0  # the teammate-free geometric twin still sees the arm


def test_outstretched_arm_positive_dv(tmp_cfg):
    """Both arms spread sideways at hip height, 5 m from the ball, inside the shot cone."""
    sc = Scene(tmp_cfg)
    xy = np.array([[sc.xg - 6.0, 0.0]], np.float32)
    kp = sc.canonical(xy)
    for side, sign in (("l", 1.0), ("r", -1.0)):
        shoulder = kp[0, KPI[f"{side}Shoulder"]]
        kp[0, KPI[f"{side}Elbow"]] = [shoulder[0], shoulder[1] + sign * 0.30, 1.00]
        kp[0, KPI[f"{side}Wrist"]] = [shoulder[0], shoulder[1] + sign * 0.58, 0.95]
    res = sc.run(kp, xy)
    assert res.dV[0] > 0
    assert res.dOmega_q[0] > 0 and res.dOmega_sr[0] > 0


def test_culling_union_of_bodies(tmp_cfg):
    """Measured body far outside the goal cone, canonical (at the tracked spot) inside it."""
    sc = Scene(tmp_cfg)
    xy = np.array([[sc.xg - 5.0, 0.0]], np.float32)
    kp = sc.canonical(xy)
    kp[..., 1] += 15.0  # the pose sits 15 m to the side of the tracked position
    res = sc.run(kp, xy)
    assert not res.culled[0]
    assert not res.H[:, 0].any() and res.G[:, 0].any()
    assert res.dV[0] < 0  # the measured body (out of the cone) blocks less than the canonical one


def test_both_bodies_out_of_cone_are_culled_and_zero(tmp_cfg):
    sc = Scene(tmp_cfg)
    xy = np.array([[sc.xg - 5.0, 20.0]], np.float32)
    res = sc.run(sc.canonical(xy), xy)
    assert res.culled[0] and res.dV[0] == 0.0


def test_size_posture_split_sums(tmp_cfg):
    sc = Scene(tmp_cfg)
    xy = np.array([[sc.xg - 6.0, 0.5], [sc.xg - 4.0, -1.0]], np.float32)
    kp = sc.canonical(xy, height=np.array([1.95, 1.70]))
    kp[0, KPI["rWrist"], 1] -= 0.4
    res = sc.run(kp, xy, heights=np.array([1.95, 1.70], np.float32))
    np.testing.assert_allclose(res.dV_size + res.dV_posture, res.dV, atol=1e-7)
    # the second defender is exactly the size-matched canonical body: all of dV is size
    assert res.dV_posture[1] == pytest.approx(0.0, abs=1e-7)


def test_fillers_shadow_like_teammates(tmp_cfg):
    sc = Scene(tmp_cfg, ball_z=1.0)
    d_xy = np.array([[sc.xg - 3.0, 0.0]], np.float32)
    kp = sc.canonical(d_xy)
    kp[0, KPI["lWrist"], 1] += 0.3
    alone = sc.run(kp, d_xy)
    shadowed = sc.run(kp, d_xy, fillers=np.array([[sc.ball[0] + 0.5, 0.0]], np.float32))
    assert alone.dV[0] != 0.0 and shadowed.dV[0] == pytest.approx(0.0, abs=1e-9)


def test_ball_inside_body_is_null(tmp_cfg):
    sc = Scene(tmp_cfg, ball_z=1.1)
    xy = np.array([[sc.ball[0], 0.0]], np.float32)
    res = sc.run(sc.canonical(xy), xy)
    assert res.contact[0] and np.isnan(res.dV[0])
    assert res.V_meas > 0  # the body holding the ball is not in the scene


def test_recompute_matches_direct(tmp_cfg, tmp_path):
    sc = Scene(tmp_cfg)
    rng = np.random.default_rng(3)
    builder = ChunkBuilder(1, 7, sc.grid.n_cells)
    direct = []
    balls = []
    for f in range(4):
        sc.ball = np.array([sc.xg - 14 + 2 * f, rng.uniform(-4, 4), 0.11], np.float32)
        xy = np.array([[sc.xg - 6 + f, rng.uniform(-2, 2)], [sc.xg - 3, 1.0]], np.float32)
        kp = sc.canonical(xy, height=np.array([1.9, 1.75]))
        kp[0, KPI["lWrist"], 1] += 0.35
        res = sc.run(kp, xy, heights=np.array([1.9, 1.75], np.float32))
        keep = ~res.culled & ~res.contact
        builder.add_frame(2 * f, sc.ball, sc.keeper, res.c, np.array([10, 11]), res.H, res.G,
                          res.Gs, keep)  # fmt: skip
        direct.append((res.dV[keep], res.dV_posture[keep]))
        balls.append(sc.ball)
    path = tmp_path / "seq.npz"
    write_chunk(builder.build(), path)
    chunk = read_chunk(path)

    q = np.stack([aim_prior(sc.m, solid_angle_weights(b, sc.grid)) for b in balls])
    s = np.stack([keeper_coverage(sc.grid, b, sc.keeper, tmp_cfg.value.keeper) for b in balls])
    base = np.array([location_base(b, sc.goal, tmp_cfg.value) for b in balls])
    dv, dv_posture = recompute_dv(chunk, q, s, base)
    np.testing.assert_allclose(dv, np.concatenate([d for d, _ in direct]), atol=1e-6)
    np.testing.assert_allclose(dv_posture, np.concatenate([p for _, p in direct]), atol=1e-6)
    assert chunk.player_id.size == dv.size > 0
