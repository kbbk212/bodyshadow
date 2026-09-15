import numpy as np
import polars as pl
import pytest
from pose_synth import KPI, walk

from bodyshadow.pose import bones


def _segments(cfg):
    return bones.segment_list(cfg.anthropometry.segments)


def test_group_bits_one_per_group(tmp_cfg):
    names = [s[0] for s in _segments(tmp_cfg)]
    bits = bones.group_bits(names)
    assert list(bits) == ["torso", "head", "upper_arm", "forearm", "thigh", "shank", "foot"]
    assert bits["thigh"] == 4 and bones.bone_group("r_forearm") == "forearm"


def test_bone_lengths_include_virtual_head(tmp_cfg):
    segs = _segments(tmp_cfg)
    L = bones.bone_lengths(walk(5), KPI, segs)
    names = [s[0] for s in segs]
    assert L[0, 0, names.index("l_thigh")] == pytest.approx(0.43, abs=0.01)
    assert L[0, 0, names.index("head")] == pytest.approx(0.10, abs=0.01)  # neck -> ear midpoint


def test_distal_joint_masked(tmp_cfg):
    segs = _segments(tmp_cfg)
    names = [s[0] for s in segs]
    pose = walk(10)
    pose[4, 0, KPI["lWrist"], 0] += 0.5  # forearm far too long at frame 4
    L = bones.bone_lengths(pose, KPI, segs)
    medians = np.nanmedian(L, axis=0)
    out, flags = bones.flag_bones(pose, L, medians, 20, segs, KPI)
    assert np.isnan(out[4, 0, KPI["lWrist"]]).all()
    assert not np.isnan(out[4, 0, KPI["lElbow"]]).any()  # proximal end kept
    bits = bones.group_bits(names)
    assert flags[4, 0] == 1 << bits["forearm"] and (np.delete(flags[:, 0], 4) == 0).all()


def test_torso_flag_masks_nothing(tmp_cfg):
    segs = _segments(tmp_cfg)
    pose = walk(10)
    pose[3, 0, KPI["neck"], 2] += 0.5
    L = bones.bone_lengths(pose, KPI, segs)
    out, flags = bones.flag_bones(pose, L, np.nanmedian(L, axis=0), 20, segs, KPI)
    assert flags[3, 0] & 1 and not np.isnan(out[3, 0, KPI["neck"]]).any()


def test_height_estimate_upright_only(tmp_cfg):
    pose = walk(100)  # head top = ear 1.60 / nose 1.62 + 0.10 = 1.72 m
    speed = np.full((100, 1), 1.0, dtype=np.float32)
    pose[50:, 0, :, 2] *= 0.7  # a crouch at speed: much lower head
    speed[50:] = 5.0
    h = bones.estimate_height(pose, speed, KPI, tmp_cfg)
    assert h[0] == pytest.approx(1.72, abs=0.005)
    speed[:] = 5.0  # never upright -> no estimate
    assert np.isnan(bones.estimate_height(pose, speed, KPI, tmp_cfg)[0])


def test_median_robust_to_10pct_outliers(tmp_cfg):
    rng = np.random.default_rng(3)
    lengths = np.concatenate([rng.normal(0.40, 0.01, 90), np.full(10, 2.0)]).astype(np.float32)
    samples = pl.LazyFrame(
        {"match_id": [1] * 100, "player_id": [7] * 100, "bone": [4] * 100, "frame": list(range(0, 200, 2)), "length_m": lengths},
        schema={"match_id": pl.Int32, "player_id": pl.Int32, "bone": pl.Int8, "frame": pl.Int32, "length_m": pl.Float32},
    )  # fmt: skip
    heights = pl.LazyFrame(
        {"match_id": [1, 1], "player_id": [7, 7], "frame": [0, 2], "upright": [True, True],
         "head_top_m": [1.80, 1.82], "head_top_raw_m": [1.9, 1.9]},
        schema={"match_id": pl.Int32, "player_id": pl.Int32, "frame": pl.Int32, "upright": pl.Boolean,
                "head_top_m": pl.Float32, "head_top_raw_m": pl.Float32},
    )  # fmt: skip
    names = [s[0] for s in _segments(tmp_cfg)]
    out = bones.aggregate_medians(samples, heights, names, tmp_cfg)
    row = out.row(0, named=True)
    assert row["bone"] == names[4] and row["n"] == 100
    assert row["median_m"] == pytest.approx(0.40, abs=0.01) and row["mad_m"] < 0.02
    assert row["height_est_m"] == pytest.approx(1.81, abs=0.001)
