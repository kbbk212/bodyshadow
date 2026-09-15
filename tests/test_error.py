import numpy as np

from bodyshadow.pose.error import mask_high_error


def test_above_threshold_becomes_nan():
    pose = np.ones((2, 1, 3, 3), dtype=np.float32)
    err = np.array([[[0.10, 0.25, 0.26]], [[0.30, np.nan, 0.05]]], dtype=np.float32)
    out = mask_high_error(pose, err, 0.25)
    assert np.isnan(out[0, 0, 2]).all() and np.isnan(out[1, 0, 0]).all()
    assert not np.isnan(out[0, 0, :2]).any() and not np.isnan(out[1, 0, 1:]).any()  # == limit kept
    assert not np.isnan(pose).any()  # input untouched
