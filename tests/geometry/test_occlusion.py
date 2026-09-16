"""Phase 3c: Omega per defender — culling equivalence, NaN semantics, team union, ball inside."""

import numpy as np
import pytest
from pose_synth import KP_NAMES, walk

from bodyshadow.geometry.capsules import CapsuleSet, capsules_from_keypoints
from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import goal_grid, solid_angle_weights
from bodyshadow.geometry.occlusion import occlusion, occlusion_frame
from bodyshadow.geometry.raycast import ray_hits_capsules

KPI = {n: i for i, n in enumerate(KP_NAMES)}
BALL = np.array([36.0, 0.0, 0.11], dtype=np.float32)


def scene(tmp_cfg, nx=74, nz=25):
    goal = GoalFrame.canonical(tmp_cfg, 105.0)
    return goal, goal_grid(goal, nx, nz)


def bodies_at(xy: list[tuple[float, float]]) -> np.ndarray:
    """One frame of upright synthetic bodies placed at the given pitch positions."""
    kp = walk(1, players=len(xy))[0]
    for i, (x, y) in enumerate(xy):
        kp[i, :, 0] += x - kp[i, KPI["midHip"], 0]
        kp[i, :, 1] += y - kp[i, KPI["midHip"], 1]
    return kp


def spheres(centres, r=0.3) -> CapsuleSet:
    c = np.asarray(centres, dtype=np.float32).reshape(-1, 3)
    n = c.shape[0]
    return CapsuleSet(
        a=c,
        b=c.copy(),
        r=np.full(n, r, dtype=np.float32),
        owner=np.arange(n, dtype=np.int32),
        seg=np.zeros(n, dtype=np.int8),
        n_owners=n,
        usable=np.ones(n, dtype=bool),
    )


def dense_omega(ball, caps, grid) -> np.ndarray:
    """Reference Omega with no culling at all: every ray against every capsule."""
    v = grid.centres - ball
    L = np.linalg.norm(v, axis=1).astype(np.float32)
    d = (v / L[:, None]).astype(np.float32)
    hits = ray_hits_capsules(ball, d, L, caps, 4096)
    w = solid_angle_weights(ball, grid)
    out = np.zeros(caps.n_owners, dtype=np.float64)
    for o in range(caps.n_owners):
        mine = hits[:, caps.owner == o]
        if mine.size:
            out[o] = (w * mine.any(axis=1)).sum()
    return out / w.sum()


def test_culled_defenders_have_zero_omega_and_no_hits(tmp_cfg):
    """The culls are a proof of no intersection: Omega must equal the uncalled dense answer."""
    _, grid = scene(tmp_cfg, nx=30, nz=10)
    rng = np.random.default_rng(11)
    for _ in range(5):
        xy = [(rng.uniform(30, 50), rng.uniform(-14, 14)) for _ in range(6)]
        caps, _ = capsules_from_keypoints(bodies_at(xy), KP_NAMES, tmp_cfg)
        res = occlusion_frame(BALL, caps, grid, tmp_cfg)
        assert np.allclose(res.omega, dense_omega(BALL, caps, grid), atol=1e-6)
        assert (res.omega[res.culled] == 0).all()


def test_closer_to_the_ball_blocks_more(tmp_cfg):
    """Both bodies are on the ball-goal line; the nearer one subtends the larger angle."""
    _, grid = scene(tmp_cfg)
    caps, _ = capsules_from_keypoints(bodies_at([(40.0, 0.0), (50.0, 0.0)]), KP_NAMES, tmp_cfg)
    res = occlusion_frame(BALL, caps, grid, tmp_cfg)
    assert res.omega[0] > res.omega[1] > 0  # 4 m from the ball vs 14 m


def test_unusable_is_nan_not_zero(tmp_cfg):
    _, grid = scene(tmp_cfg, nx=30, nz=10)
    kp = bodies_at([(50.0, 0.0), (50.0, 1.0)])
    kp[1, KPI["lHip"]] = np.nan  # a thigh is gone: not usable for geometry
    caps, _ = capsules_from_keypoints(kp, KP_NAMES, tmp_cfg)
    res = occlusion_frame(BALL, caps, grid, tmp_cfg)
    assert res.omega[0] > 0
    assert np.isnan(res.omega[1]) and np.isnan(res.blocked_sr[1])


def test_team_omega_between_max_and_sum(tmp_cfg):
    _, grid = scene(tmp_cfg, nx=40, nz=14)
    caps, _ = capsules_from_keypoints(
        bodies_at([(48.0, 0.3), (48.0, -0.3), (44.0, 0.0)]), KP_NAMES, tmp_cfg
    )
    res = occlusion_frame(BALL, caps, grid, tmp_cfg)
    assert res.omega_team >= np.nanmax(res.omega) - 1e-6
    assert res.omega_team <= np.nansum(res.omega) + 1e-6
    assert res.omega_team < np.nansum(res.omega)  # they overlap, so the union is strictly smaller


def test_ball_inside_flagged(tmp_cfg):
    _, grid = scene(tmp_cfg, nx=30, nz=10)
    caps = spheres([BALL + np.array([0.05, 0.0, 0.0]), [48.0, 0.0, 1.0]], r=0.3)
    res = occlusion_frame(BALL, caps, grid, tmp_cfg)
    assert res.ball_inside.tolist() == [True, False]
    assert np.isnan(res.omega[0])  # geometry.exclude_ball_inside_body is true by default
    assert res.omega[1] > 0


def test_ball_inside_kept_when_configured(make_cfg):
    cfg = make_cfg({"geometry.exclude_ball_inside_body": False})
    _, grid = scene(cfg, nx=30, nz=10)
    caps = spheres([BALL + np.array([0.05, 0.0, 0.0])], r=0.3)
    res = occlusion_frame(BALL, caps, grid, cfg)
    assert res.ball_inside[0]
    assert res.omega[0] == 1.0  # a body around the ball blocks the whole goal


def test_keep_hits_matches_the_reduction(tmp_cfg):
    _, grid = scene(tmp_cfg, nx=30, nz=10)
    caps, _ = capsules_from_keypoints(bodies_at([(48.0, 0.0), (44.0, 2.0)]), KP_NAMES, tmp_cfg)
    res = occlusion_frame(BALL, caps, grid, tmp_cfg, keep_hits=True)
    w = solid_angle_weights(BALL, grid)
    assert res.hits.shape == (grid.n_cells, caps.n_owners)
    assert np.allclose(res.hits.T @ w / res.goal_sr, np.nan_to_num(res.omega), atol=1e-6)


def test_omega_uniform_differs_from_weighted(tmp_cfg):
    _, grid = scene(tmp_cfg)
    caps, _ = capsules_from_keypoints(bodies_at([(44.0, 7.2)]), KP_NAMES, tmp_cfg)  # on the line
    res = occlusion_frame(np.array([36.0, 14.0, 0.11], np.float32), caps, grid, tmp_cfg)
    assert res.omega[0] > 0 and res.omega_uniform[0] > 0
    assert not np.isclose(res.omega[0], res.omega_uniform[0], rtol=1e-3)


def test_goal_sr_matches_the_weights(tmp_cfg):
    _, grid = scene(tmp_cfg, nx=30, nz=10)
    res = occlusion_frame(BALL, spheres([[48.0, 0.0, 1.0]]), grid, tmp_cfg)
    assert np.isclose(res.goal_sr, float(solid_angle_weights(BALL, grid).sum()))


def test_empty_capsule_set(tmp_cfg):
    _, grid = scene(tmp_cfg, nx=10, nz=4)
    empty = CapsuleSet(
        a=np.zeros((0, 3), np.float32),
        b=np.zeros((0, 3), np.float32),
        r=np.zeros(0, np.float32),
        owner=np.zeros(0, np.int32),
        seg=np.zeros(0, np.int8),
        n_owners=0,
        usable=np.zeros(0, bool),
    )
    res = occlusion_frame(BALL, empty, grid, tmp_cfg)
    assert res.omega.size == 0 and res.omega_team == 0.0


def test_occlusion_wrapper(tmp_cfg):
    _, grid = scene(tmp_cfg, nx=30, nz=10)
    caps, _ = capsules_from_keypoints(bodies_at([(48.0, 0.0)]), KP_NAMES, tmp_cfg)
    assert occlusion(caps, BALL, grid, tmp_cfg) == pytest.approx(
        float(occlusion_frame(BALL, caps, grid, tmp_cfg).omega[0])
    )
    two, _ = capsules_from_keypoints(bodies_at([(48.0, 0.0), (44.0, 0.0)]), KP_NAMES, tmp_cfg)
    with pytest.raises(ValueError, match="one defender"):
        occlusion(two, BALL, grid, tmp_cfg)
