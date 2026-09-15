import numpy as np
from pose_synth import walk

from bodyshadow.pose.interpolate import interpolate_gaps


def test_short_gap_filled_linearly():
    pose = np.zeros((10, 1, 1, 3), dtype=np.float32)
    pose[:, 0, 0, 0] = np.arange(10)
    pose[3:6] = np.nan  # 3-frame gap
    out, filled = interpolate_gaps(pose, max_gap=5)
    np.testing.assert_allclose(out[:, 0, 0, 0], np.arange(10))
    assert filled[3:6, 0, 0].all() and filled.sum() == 3


def test_long_gap_untouched():
    pose = walk(30)
    pose[5:12, 0, 4] = np.nan  # 7 frames > max_gap
    out, filled = interpolate_gaps(pose, max_gap=5)
    assert np.isnan(out[5:12, 0, 4]).all() and not filled.any()


def test_no_extrapolation_at_edges():
    pose = walk(30)
    pose[:3, 0, 2] = np.nan
    pose[-2:, 0, 2] = np.nan
    out, filled = interpolate_gaps(pose, max_gap=5)
    assert np.isnan(out[:3, 0, 2]).all() and np.isnan(out[-2:, 0, 2]).all() and not filled.any()
