"""Phase 7h: head and torso yaw, and the swing rule."""

import numpy as np
import pytest

from bodyshadow.pose import head


def head_at(deg: float, n: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.radians(deg)
    forward = np.array([np.cos(a), np.sin(a)])
    left = np.array([-np.sin(a), np.cos(a)])
    return (
        np.tile(0.1 * forward, (n, 1)),
        np.tile(0.07 * left, (n, 1)),
        np.tile(-0.07 * left, (n, 1)),
    )


@pytest.mark.parametrize("deg", [0.0, 60.0, -135.0, 179.0])
def test_both_head_methods_recover_the_turn(deg):
    nose, l_ear, r_ear = head_at(deg)
    assert head.yaw_nose(nose, l_ear, r_ear) == pytest.approx(deg, abs=1e-6)
    assert head.yaw_ears(nose, l_ear, r_ear) == pytest.approx(deg, abs=1e-6)


def test_torso_yaw_is_signed_by_the_nose():
    nose, l_shoulder, r_shoulder = head_at(30.0)
    neck = np.zeros_like(nose)
    assert head.yaw_torso(l_shoulder, r_shoulder, nose, neck) == pytest.approx(30.0, abs=1e-6)
    assert head.yaw_torso(r_shoulder, l_shoulder, nose, neck) == pytest.approx(30.0, abs=1e-6)


def test_wrap_and_angle_to_target():
    assert head.wrap_deg(np.array([190.0, -190.0])) == pytest.approx([-170.0, 170.0])
    yaw = np.array([170.0])
    angle = head.angle_to(yaw, np.zeros((1, 2)), np.array([[-1.0, -0.1763]]))
    assert angle == pytest.approx([20.0], abs=0.01)


def test_missing_joint_stays_missing():
    nose, l_ear, r_ear = head_at(10.0)
    nose[1] = np.nan
    assert np.isnan(head.yaw_nose(nose, l_ear, r_ear)[1])
    assert np.isnan(head.yaw_ears(nose, l_ear, r_ear)[1])


def swing(out: float, seconds: float, fps: int = 25, pad: int = 10) -> np.ndarray:
    k = int(round(seconds * fps / 2))
    up, down = np.linspace(0, out, k + 1), np.linspace(out, 0, k + 1)[1:]
    return np.concatenate([np.zeros(pad), up, down, np.zeros(pad)])


def test_a_scan_counts_once():
    assert head.count_swings(swing(60, 1.0), 25, 45, 1.5) == 1


def test_two_scans_count_twice():
    assert head.count_swings(np.concatenate([swing(60, 1.0), swing(70, 1.0)]), 25, 45, 1.5) == 2


def test_a_small_turn_does_not_count():
    assert head.count_swings(swing(40, 1.0), 25, 45, 1.5) == 0


def test_a_slow_drift_does_not_count():
    assert head.count_swings(swing(60, 4.0), 25, 45, 1.5) == 0
    assert head.count_swings(np.linspace(0, 90, 100), 25, 45, 1.5) == 0


def test_a_swing_cut_by_the_window_does_not_count():
    x = swing(60, 1.0)
    assert head.count_swings(x[:20], 25, 45, 1.5) == 0
    assert head.count_swings(x[20:], 25, 45, 1.5) == 0


def test_a_gap_inside_the_swing_rules_it_out():
    x = swing(60, 1.0)
    x[int(x.argmax()) - 3] = np.nan
    assert head.count_swings(x, 25, 45, 1.5) == 0


def test_a_gap_outside_the_swing_is_harmless():
    x = swing(60, 1.0, pad=20)
    x[2] = np.nan
    assert head.count_swings(x, 25, 45, 1.5) == 1


def test_plateau_counts_once():
    x = swing(60, 1.0)
    x[int(x.argmax()) + 1] = x.max()
    assert head.count_swings(x, 25, 45, 1.5) == 1


def test_a_small_wobble_at_the_top_counts_once():
    up, down = np.linspace(0, 80, 8), np.linspace(80, 0, 8)
    x = np.concatenate([np.zeros(5), up, [70.0, 80.0, 72.0], down, np.zeros(5)])
    assert head.count_swings(x, 25, 45, 1.5) == 1
