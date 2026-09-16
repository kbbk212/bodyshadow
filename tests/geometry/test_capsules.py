"""Phase 3a: keypoints -> capsules. Written before the kernel (3b), which trusts these arrays."""

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pose_synth import KP_NAMES, walk

from bodyshadow.geometry.capsules import (
    DERIVED_POINTS,
    capsules_from_keypoints,
    derive_keypoints,
    radius_scale,
    segment_table,
    usable_mask,
)

KPI = {n: i for i, n in enumerate(KP_NAMES)}


def bodies(defenders: int = 3, noise_m: float = 0.0, seed: int = 0) -> np.ndarray:
    """`(D, K, 3)` one frame of standing/walking synthetic bodies."""
    return walk(1, players=defenders, noise_m=noise_m, seed=seed)[0]


def build(kp: np.ndarray, cfg, scale=None):
    return capsules_from_keypoints(kp, KP_NAMES, cfg, scale=scale)


def test_segment_count_matches_config(tmp_cfg):
    kp = bodies(3)
    caps, missing = build(kp, tmp_cfg)
    n_seg = len(segment_table(tmp_cfg))
    assert n_seg == len(tmp_cfg.anthropometry.segments)
    assert caps.owner.size == 3 * n_seg
    assert not missing.any()
    assert caps.n_owners == 3
    assert caps.usable.all()
    assert np.array_equal(np.unique(caps.seg), np.arange(n_seg))


def test_missing_wrist_drops_only_forearm(tmp_cfg):
    kp = bodies(2)
    kp[1, KPI["lWrist"]] = np.nan
    caps, missing = build(kp, tmp_cfg)
    n_seg = len(segment_table(tmp_cfg))
    assert caps.owner.size == 2 * n_seg - 1
    assert missing.sum() == 1
    dropped = [n for n, *_ in segment_table(tmp_cfg)][np.argmax(missing[1])]
    assert dropped == "l_forearm"
    assert caps.usable.all()


def test_missing_hip_marks_unusable(tmp_cfg):
    kp = bodies(2)
    kp[0, KPI["lHip"]] = np.nan
    caps, missing = build(kp, tmp_cfg)
    names = [n for n, *_ in segment_table(tmp_cfg)]
    assert [names[i] for i in np.flatnonzero(missing[0])] == ["l_thigh"]
    assert "torso" in [names[int(s)] for s in caps.seg[caps.owner == 0]]  # provider midHip survives
    assert not caps.usable[0]
    assert caps.usable[1]


def test_derived_points_ear_midpoint(tmp_cfg):
    kp = bodies(1)
    ext, names = derive_keypoints(kp, KP_NAMES)
    assert names[-2:] == DERIVED_POINTS
    head = ext[0, names.index("headCentre")]
    expected = 0.5 * (kp[0, KPI["lEar"]] + kp[0, KPI["rEar"]])
    assert np.allclose(head, expected, atol=1e-6)
    shoulder = ext[0, names.index("midShoulder")]
    assert np.allclose(shoulder, 0.5 * (kp[0, KPI["lShoulder"]] + kp[0, KPI["rShoulder"]]))


def test_derived_head_falls_back_to_nose_then_neck(tmp_cfg):
    kp = bodies(3)
    kp[1, KPI["lEar"]] = np.nan  # -> nose fallback, offset backwards along facing (+x)
    kp[2, [KPI["lEar"], KPI["rEar"], KPI["nose"]]] = np.nan  # -> neck fallback, up the torso
    ext, names = derive_keypoints(kp, KP_NAMES)
    hc = ext[:, names.index("headCentre")]
    assert np.allclose(hc[1], kp[1, KPI["nose"]] - np.array([0.08, 0.0, 0.0]), atol=1e-5)
    assert np.allclose(hc[2], kp[2, KPI["neck"]] + np.array([0.0, 0.0, 0.15]), atol=1e-5)
    assert np.isfinite(hc).all()


def test_derived_head_is_nan_when_every_fallback_is_missing(tmp_cfg):
    kp = bodies(1)
    for j in ("lEar", "rEar", "nose", "neck", "lShoulder", "rShoulder"):
        kp[0, KPI[j]] = np.nan
    ext, names = derive_keypoints(kp, KP_NAMES)
    assert np.isnan(ext[0, names.index("headCentre")]).all()


def test_mid_points_fall_back_to_the_pair(tmp_cfg):
    kp = bodies(1)
    kp[0, KPI["midHip"]] = np.nan
    kp[0, KPI["neck"]] = np.nan
    ext, names = derive_keypoints(kp, KP_NAMES)
    assert np.allclose(ext[0, KPI["midHip"]], 0.5 * (kp[0, KPI["lHip"]] + kp[0, KPI["rHip"]]))
    assert np.allclose(
        ext[0, KPI["neck"]], 0.5 * (kp[0, KPI["lShoulder"]] + kp[0, KPI["rShoulder"]])
    )


def test_derive_rejects_already_derived(tmp_cfg):
    kp = bodies(1)
    ext, names = derive_keypoints(kp, KP_NAMES)
    with pytest.raises(ValueError, match="already derived"):
        derive_keypoints(ext, names)


def test_feet_capsules_present(tmp_cfg):
    kp = bodies(2)
    kp[1, KPI["lBigToe"]] = np.nan
    caps, _ = build(kp, tmp_cfg)
    names = [n for n, *_ in segment_table(tmp_cfg)]
    feet0 = [names[int(s)] for s in caps.seg[caps.owner == 0] if names[int(s)].endswith("foot")]
    feet1 = [names[int(s)] for s in caps.seg[caps.owner == 1] if names[int(s)].endswith("foot")]
    assert sorted(feet0) == ["l_foot", "r_foot"]
    assert feet1 == ["r_foot"]
    assert caps.usable.all()


def test_zero_length_segment_is_a_sphere(tmp_cfg):
    kp = bodies(1)
    kp[0, KPI["lElbow"]] = kp[0, KPI["lShoulder"]]  # collapse the upper arm
    caps, missing = build(kp, tmp_cfg)
    names = [n for n, *_ in segment_table(tmp_cfg)]
    i = int(np.flatnonzero(caps.seg == names.index("l_upper_arm"))[0])
    assert not missing.any()
    assert np.allclose(caps.a[i], caps.b[i])
    centres, radii = caps.capsule_bounds()
    assert np.isclose(radii[i], caps.r[i])  # half-length 0 -> the sphere is the capsule


def test_radius_multiplier_applies_uniformly(make_cfg):
    kp = bodies(2)
    base, _ = build(kp, make_cfg())
    doubled, _ = build(kp, make_cfg({"anthropometry.radius_multiplier": 2.0}))
    assert np.allclose(doubled.r, 2.0 * base.r)
    assert np.allclose(doubled.a, base.a)  # lengths are measured, never scaled


def test_scale_applies_per_defender(tmp_cfg):
    kp = bodies(2)
    caps, _ = build(kp, tmp_cfg, scale=np.array([1.0, 1.1], dtype=np.float32))
    n_seg = len(segment_table(tmp_cfg))
    assert np.allclose(caps.r[caps.owner == 1], 1.1 * caps.r[caps.owner == 0], rtol=1e-5)
    assert caps.r.size == 2 * n_seg


def test_torso_mode_dual_replaces_the_torso(make_cfg):
    cfg = make_cfg({"anthropometry.torso_mode": "dual"})
    names = [n for n, *_ in segment_table(cfg)]
    assert "torso" not in names
    assert names[:2] == ["l_torso", "r_torso"]
    caps, _ = build(bodies(1), cfg)
    assert caps.owner.size == len(names)
    assert caps.usable.all()  # the usability rule reads the config segments, not the capsules


def test_torso_mode_must_be_known(make_cfg):
    with pytest.raises(ValueError, match="torso_mode"):
        segment_table(make_cfg({"anthropometry.torso_mode": "triple"}))


def test_usable_segments_must_exist(make_cfg):
    cfg = make_cfg({"pose.usable_segments": ["torso", "tail"]})
    with pytest.raises(ValueError, match="usable_segments"):
        usable_mask(*derive_keypoints(bodies(1), KP_NAMES), cfg)


def _medians(rows: list[tuple[int, str, float, float | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": pl.Series([1] * len(rows), dtype=pl.Int32),
            "player_id": pl.Series([r[0] for r in rows], dtype=pl.Int32),
            "bone": pl.Series([r[1] for r in rows], dtype=pl.Categorical),
            "median_m": pl.Series([r[2] for r in rows], dtype=pl.Float32),
            "mad_m": pl.Series([0.01] * len(rows), dtype=pl.Float32),
            "n": pl.Series([50] * len(rows), dtype=pl.Int32),
            "height_est_m": pl.Series([r[3] for r in rows], dtype=pl.Float32),
        }
    )


def test_radius_scale_clipped(tmp_cfg):
    df = _medians([(1, "torso", 0.5, 1.20), (2, "torso", 0.5, 2.40), (3, "torso", 0.5, 1.80)])
    scale = radius_scale(df, np.array([1, 2, 3, 9]), tmp_cfg)
    assert scale.dtype == np.float32
    assert np.allclose(scale, [0.85, 1.15, 1.0, 1.0])  # player 9 is absent -> reference height


def test_radius_scale_uses_height_when_in_range(tmp_cfg):
    df = _medians([(1, "torso", 0.5, 1.89)])
    assert np.allclose(radius_scale(df, np.array([1]), tmp_cfg), [1.89 / 1.80], atol=1e-6)


def test_radius_scale_falls_back_to_stacked_bones(tmp_cfg):
    rows = [
        (1, "l_shank", 0.42, None), (1, "r_shank", 0.42, None),
        (1, "l_thigh", 0.44, None), (1, "r_thigh", 0.44, None),
        (1, "torso", 0.52, None), (1, "head", 0.24, None),
    ]  # fmt: skip
    scale = radius_scale(_medians(rows), np.array([1]), tmp_cfg)
    assert np.allclose(scale, [(0.42 + 0.44 + 0.52 + 0.24 + 0.08) / 1.80], atol=1e-6)


def test_radius_scale_without_bones_uses_reference(tmp_cfg):
    df = _medians([(1, "torso", 0.52, None)])  # no full stack -> reference height
    assert np.allclose(radius_scale(df, np.array([1]), tmp_cfg), [1.0])


def test_radius_scale_off(make_cfg):
    cfg = make_cfg({"anthropometry.scale_radii_by_height": False})
    df = _medians([(1, "torso", 0.5, 1.20)])
    assert np.allclose(radius_scale(df, np.array([1]), cfg), [1.0])


def test_transform_is_rigid(tmp_cfg):
    caps, _ = build(bodies(2), tmp_cfg)
    theta = 0.7
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    moved = caps.transform(R, np.array([3.0, -2.0, 0.5], dtype=np.float32))
    assert np.allclose(moved.r, caps.r)
    before = np.linalg.norm(caps.a - caps.b[:, None], axis=-1)
    after = np.linalg.norm(moved.a - moved.b[:, None], axis=-1)
    assert np.allclose(before, after, atol=1e-4)
    assert moved.a.dtype == np.float32


def test_subset_reindexes_owners(tmp_cfg):
    kp = bodies(4)
    kp[2, KPI["lWrist"]] = np.nan
    caps, _ = build(kp, tmp_cfg)
    sub = caps.subset(np.array([2, 3]))
    assert sub.n_owners == 2
    assert set(np.unique(sub.owner).tolist()) == {0, 1}
    assert sub.owner.size == caps.owner.size - 2 * len(segment_table(tmp_cfg))
    assert np.array_equal(sub.usable, caps.usable[[2, 3]])


def test_bounds_of_an_owner_without_capsules(tmp_cfg):
    kp = bodies(2)
    kp[0] = np.nan
    caps, _ = build(kp, tmp_cfg)
    centres, radii = caps.bounds()
    assert np.isnan(centres[0]).all()
    assert radii[0] == 0.0
    assert np.isfinite(centres[1]).all()


@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    seed=st.integers(min_value=0, max_value=1000),
    noise=st.floats(min_value=0.0, max_value=0.4),
    n=st.integers(min_value=1, max_value=4),
)
def test_bounds_contain_all_capsules(tmp_cfg, seed, noise, n):
    """Every point on every capsule surface lies inside its owner's bounding sphere."""
    caps, _ = build(bodies(n, noise_m=noise, seed=seed), tmp_cfg)
    centres, radii = caps.bounds()
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(16, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for t in np.linspace(0.0, 1.0, 5):
        axis = caps.a + t * (caps.b - caps.a)  # (N, 3)
        surface = axis[:, None] + caps.r[:, None, None] * dirs[None]  # (N, 16, 3)
        d = np.linalg.norm(surface - centres[caps.owner][:, None], axis=-1)
        assert (d <= radii[caps.owner][:, None] + 1e-4).all()


def test_no_float64(tmp_cfg):
    caps, missing = build(bodies(3), tmp_cfg, scale=np.array([1.0, 1.0, 1.05]))
    assert (caps.a.dtype, caps.b.dtype, caps.r.dtype) == (np.float32,) * 3
    assert (caps.owner.dtype, caps.seg.dtype) == (np.int32, np.int8)
    assert missing.dtype == np.bool_
    for arr in (*caps.bounds(), *caps.capsule_bounds()):
        assert arr.dtype == np.float32
    assert derive_keypoints(bodies(1), KP_NAMES)[0].dtype == np.float32
