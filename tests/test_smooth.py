import numpy as np
import pytest

from bodyshadow.pose.smooth import fitting_window, smooth_savgol

WINDOW, ORDER = 11, 2


def test_polynomial_preserved():
    t = np.linspace(0, 2, 60, dtype=np.float32)
    pose = np.zeros((60, 1, 1, 3), dtype=np.float32)
    pose[:, 0, 0, 0] = 1.5 * t**2 - t + 0.3
    np.testing.assert_allclose(smooth_savgol(pose, WINDOW, ORDER), pose, atol=1e-4)


def test_no_lag_on_step_turn():
    rng = np.random.default_rng(0)
    t = np.arange(200) / 25
    x = np.where(t < 4, 3.0 * t, 24.0 - 3.0 * (t - 4)).astype(np.float32)  # sharp reversal at 4 s
    pose = np.zeros((200, 1, 1, 3), dtype=np.float32)
    pose[:, 0, 0, 0] = x + rng.normal(0, 0.05, 200)
    smoothed = smooth_savgol(pose, WINDOW, ORDER)[:, 0, 0, 0]
    v_true, v_smooth = np.diff(x), np.diff(smoothed)
    lags = np.arange(-10, 11)
    xcorr = [np.corrcoef(v_true[15:-15], np.roll(v_smooth, -k)[15:-15])[0, 1] for k in lags]
    assert lags[int(np.argmax(xcorr))] == 0
    assert np.std(np.diff(smoothed, 2)) < 0.5 * np.std(np.diff(pose[:, 0, 0, 0], 2))  # less jitter


def test_short_runs_handled():
    pose = np.full((30, 1, 1, 3), np.nan, dtype=np.float32)
    rng = np.random.default_rng(1)
    pose[0:7, 0, 0] = rng.normal(size=(7, 3))  # shorter than the window -> window 7
    pose[10:13, 0, 0] = rng.normal(size=(3, 3))  # 3 < polyorder + 2 -> raw
    out = smooth_savgol(pose, WINDOW, ORDER)
    assert not np.isnan(out[0:7]).any() and not np.allclose(out[0:7], pose[0:7])
    np.testing.assert_array_equal(out[10:13], pose[10:13])
    assert np.isnan(out[13:]).all()
    assert (fitting_window(7, 11, 2), fitting_window(8, 11, 2), fitting_window(3, 11, 2)) == (7, 7, None)  # fmt: skip
    with pytest.raises(ValueError):
        smooth_savgol(pose, 10, ORDER)
