"""Phase 3c: projected width — the union is the point (a hull would swallow the gaps)."""

import numpy as np
import pytest
from pose_synth import KP_NAMES, walk

from bodyshadow.geometry.capsules import CapsuleSet, capsules_from_keypoints
from bodyshadow.geometry.width import lateral_axis, projected_width

KPI = {n: i for i, n in enumerate(KP_NAMES)}
X = np.array([1.0, 0.0, 0.0], dtype=np.float32)


def one_capsule(a, b, r) -> CapsuleSet:
    return CapsuleSet(
        a=np.array([a], dtype=np.float32),
        b=np.array([b], dtype=np.float32),
        r=np.float32([r]),
        owner=np.zeros(1, np.int32),
        seg=np.zeros(1, np.int8),
        n_owners=1,
        usable=np.ones(1, bool),
    )


def test_single_vertical_capsule_width_is_2r():
    caps = one_capsule((0.0, 0.0, 0.0), (0.0, 0.0, 1.8), 0.14)
    res = projected_width(caps, X)
    assert res.union_m[0] == pytest.approx(0.28, abs=1e-6)
    assert res.extent_m[0] == pytest.approx(0.28, abs=1e-6)


def test_width_invariant_to_direction_sign():
    caps = one_capsule((0.0, 0.2, 0.0), (0.3, -0.1, 1.8), 0.1)
    a = projected_width(caps, X)
    b = projected_width(caps, -X)
    assert a.union_m == pytest.approx(b.union_m)
    assert a.extent_m == pytest.approx(b.extent_m)


def test_lateral_axis_needs_a_horizontal_direction():
    with pytest.raises(ValueError, match="horizontal"):
        lateral_axis(np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert np.allclose(lateral_axis(np.array([2.0, 0.0, 5.0])), [0.0, 1.0, 0.0])


def test_arm_gap_union_less_than_extent():
    """Torso plus a detached arm: the union skips the air between them, the extent does not."""
    caps = CapsuleSet(
        a=np.array([[0.0, 0.0, 0.9], [0.0, 0.8, 1.4]], dtype=np.float32),
        b=np.array([[0.0, 0.0, 1.5], [0.0, 1.1, 1.4]], dtype=np.float32),
        r=np.float32([0.14, 0.05]),
        owner=np.zeros(2, np.int32),
        seg=np.arange(2, dtype=np.int8),
        n_owners=1,
        usable=np.ones(1, bool),
    )
    res = projected_width(caps, X)
    assert res.union_m[0] == pytest.approx(0.28 + 0.40, abs=1e-6)  # 2r torso + arm interval
    assert res.extent_m[0] == pytest.approx(1.15 + 0.14, abs=1e-6)  # -0.14 .. 1.15
    assert res.union_m[0] < res.extent_m[0]


def test_overlapping_capsules_are_not_double_counted():
    caps = CapsuleSet(
        a=np.array([[0.0, 0.0, 0.9], [0.0, 0.1, 0.9]], dtype=np.float32),
        b=np.array([[0.0, 0.0, 1.5], [0.0, 0.1, 1.5]], dtype=np.float32),
        r=np.float32([0.14, 0.14]),
        owner=np.zeros(2, np.int32),
        seg=np.arange(2, dtype=np.int8),
        n_owners=1,
        usable=np.ones(1, bool),
    )
    res = projected_width(caps, X)
    assert res.union_m[0] == pytest.approx(0.38, abs=1e-6)  # -0.14 .. 0.24, not 0.28 + 0.28


def test_per_defender_union_is_independent(tmp_cfg):
    """Identical bodies 20 m apart: the per-owner reduction must not merge or shift them."""
    kp = walk(1, players=3)[0]
    for i in range(3):
        kp[i, :, 1] += 20.0 * i
    caps, _ = capsules_from_keypoints(kp, KP_NAMES, tmp_cfg)
    res = projected_width(caps, X)
    assert np.allclose(res.union_m, res.union_m[0], rtol=1e-5)
    assert np.allclose(res.extent_m, res.extent_m[0], rtol=1e-5)


def test_z_band_excludes_arms_for_ground_band(tmp_cfg):
    """A ground pass is not blocked by a raised arm: the band drops it, the legs stay."""
    kp = walk(1, players=1)[0]
    kp[0, KPI["lWrist"], 1] += 0.8  # arm out to the side, at ~0.9 m height
    kp[0, KPI["lElbow"], 1] += 0.4
    caps, _ = capsules_from_keypoints(kp, KP_NAMES, tmp_cfg)
    full = projected_width(caps, X)
    ground = projected_width(caps, X, z_band=(0.0, 0.3))
    assert ground.union_m[0] < full.union_m[0]
    assert ground.union_m[0] > 0  # the feet and shanks are in the band


def test_z_band_above_the_body_is_nan(tmp_cfg):
    kp = walk(1, players=1)[0]
    caps, _ = capsules_from_keypoints(kp, KP_NAMES, tmp_cfg)
    res = projected_width(caps, X, z_band=(5.0, 6.0))
    assert np.isnan(res.union_m[0]) and np.isnan(res.extent_m[0])


def test_real_body_width_is_plausible(tmp_cfg):
    """A standing synthetic body seen from the front is about half a metre across."""
    kp = walk(1, players=1)[0]
    caps, _ = capsules_from_keypoints(kp, KP_NAMES, tmp_cfg)
    res = projected_width(caps, X)
    assert 0.4 < res.union_m[0] < 0.8
    assert res.union_m[0] <= res.extent_m[0] + 1e-6


def test_no_float64(tmp_cfg):
    kp = walk(1, players=2)[0]
    caps, _ = capsules_from_keypoints(kp, KP_NAMES, tmp_cfg)
    res = projected_width(caps, X)
    assert res.union_m.dtype == np.float32 and res.extent_m.dtype == np.float32
