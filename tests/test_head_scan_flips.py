"""Phase 7h D2: the display/recount median removes one-frame flips and keeps NaN frames NaN."""

import numpy as np

from bodyshadow.pose import head
from scripts.head_scan_flips import rolling_median


def test_one_frame_flip_is_removed_and_real_swing_kept():
    x = np.full(60, 20.0)
    x[10] = 170.0  # one-frame flip
    x[30:40] = 120.0  # a 0.4 s look away
    assert head.count_swings(x, 25, 45.0, 1.5) == 2
    assert head.count_swings(rolling_median(x, 5), 25, 45.0, 1.5) == 1


def test_nan_frames_stay_nan():
    x = np.array([10.0, np.nan, 30.0, 40.0, 50.0])
    y = rolling_median(x, 3)
    assert np.isnan(y[1]) and np.isfinite(y[[0, 2, 3, 4]]).all()
