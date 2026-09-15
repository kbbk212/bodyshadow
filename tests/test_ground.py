import numpy as np
import pytest
from pose_synth import KPI, walk

from bodyshadow.io.joints import FOOT_JOINTS
from bodyshadow.pose.ground import anchor, ground_offsets, odd_window

FOOT = [KPI[j] for j in FOOT_JOINTS]
WINDOW = odd_window(25)
HEIGHT = 0.03


def _offsets(pose, mode="rolling"):
    return ground_offsets(pose, FOOT, WINDOW, HEIGHT, mode)


def test_constant_offset_removed():
    pose = walk(100)
    lifted = pose.copy()
    lifted[..., 2] += 0.12  # provider datum 12 cm too high
    anchored = anchor(lifted, _offsets(lifted))
    lowest = np.nanmin(anchored[:, :, FOOT, 2], axis=-1)
    assert lowest == pytest.approx(np.full_like(lowest, HEIGHT), abs=1e-5)
    assert anchored[:, 0, KPI["nose"], 2] == pytest.approx(pose[:, 0, KPI["nose"], 2], abs=1e-5)


def test_short_jump_preserved():
    pose = walk(100)
    jumped = pose.copy()
    jumped[40:50, :, :, 2] += 0.4  # a 0.4 s header jump of 0.4 m
    anchored = anchor(jumped, _offsets(jumped))
    rise = anchored[45, 0, KPI["nose"], 2] - anchored[20, 0, KPI["nose"], 2]
    assert rise == pytest.approx(0.4, abs=0.01)
    per_frame = anchor(jumped, _offsets(jumped, "per_frame"))  # the naive rule removes the jump
    assert per_frame[45, 0, KPI["nose"], 2] - per_frame[20, 0, KPI["nose"], 2] == pytest.approx(0.0, abs=0.01)  # fmt: skip


def test_no_feet_gives_nan_offset():
    pose = walk(100)
    pose[:, :, FOOT] = np.nan
    pose[70:, :, FOOT[0]] = walk(30)[:, :, FOOT[0]]  # feet reappear at frame 70
    off = _offsets(pose)
    assert np.isnan(off[:57, 0]).all()  # no foot joint within +-12 frames
    assert np.isfinite(off[58:, 0]).all()


def test_mode_none_is_identity():
    pose = walk(30)
    off = _offsets(pose, "none")
    assert (off == 0).all() and np.array_equal(anchor(pose, off), pose)
    with pytest.raises(ValueError):
        _offsets(pose, "sometimes")


def test_implausible_offset_is_nan():
    pose = walk(100)
    pose[:, :, FOOT] = np.nan
    pose[48:50, :, FOOT[0], 2] = 1.2  # two stray foot samples 1.2 m up, nothing else in the window
    off = ground_offsets(pose, FOOT, WINDOW, HEIGHT, "rolling", max_abs_offset_m=0.30)
    assert np.isnan(off).all()
    lifted = walk(100)
    lifted[..., 2] += 0.12  # genuine datum drift survives the cap
    assert np.isfinite(ground_offsets(lifted, FOOT, WINDOW, HEIGHT, "rolling", 0.30)).all()


def test_odd_window():
    assert (odd_window(25.0), odd_window(24.4), odd_window(0.2)) == (25, 25, 1)
