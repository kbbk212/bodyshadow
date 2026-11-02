"""Phase 7g: 2D onset, censoring, the hold, and the 3D onset on synthetic bodies."""

import numpy as np
import pytest

from bodyshadow.shadow import reaction

DT = 0.1


def ramp(start_s, n=16, top=3.0, base=0.0):
    """Velocity along u: `base` until `start_s`, then rising 5 m/s per second up to `base + top`."""
    t = np.arange(n) * DT
    return base + np.clip((t - start_s) * 5.0, 0.0, top)


def test_onset_time_interpolated():
    lat, cen = reaction.onset_latency(ramp(0.4), DT, 1.0, 3)
    assert not cen and lat == pytest.approx(0.6, abs=0.01)  # 0.4 s + 1 m/s at 5 m/s per second


def test_onset_is_relative_to_the_starting_velocity():
    lat, _ = reaction.onset_latency(ramp(0.4, base=2.0), DT, 1.0, 3)
    assert lat == pytest.approx(0.6, abs=0.01)
    steady, cen = reaction.onset_latency(np.full(16, 5.0), DT, 1.0, 3)
    assert cen and steady == pytest.approx(1.5)  # already fast, but never speeding up


def test_still_defender_is_censored_at_the_window():
    lat, cen = reaction.onset_latency(np.zeros(16), DT, 1.0, 3)
    assert cen and lat == pytest.approx(1.5)


def test_a_blip_does_not_count_and_the_hold_must_fit():
    blip = np.zeros(16)
    blip[3] = 2.0
    assert reaction.onset_latency(blip, DT, 1.0, 3)[1]
    late = ramp(1.3)  # rises too late to hold inside the window
    assert reaction.onset_latency(late, DT, 1.0, 3)[1]


def test_nan_never_qualifies():
    a = ramp(0.2)
    a[5] = np.nan
    lat, cen = reaction.onset_latency(a, DT, 1.0, 3)
    assert not cen and lat > 0.5
    assert reaction.onset_latency(np.full(16, np.nan), DT, 1.0, 3)[1]


class Cfg:
    class reaction:
        hold_3d_s = 0.12
        yaw_rate_dps = 90.0
        acc_mps2 = 2.0


def body(angle_deg, along=None, n=38, fps=25):
    """A body whose facing is `angle_deg(t)` from +x, moving `along(t)` along +x."""
    t = np.arange(n) / fps
    ang = np.radians(angle_deg(t))
    f = np.column_stack([np.cos(ang), np.sin(ang)])
    side = np.column_stack([-f[:, 1], f[:, 0]])
    c = np.column_stack([(along(t) if along else np.zeros(n)), np.zeros(n)])
    return {
        "midHip": c, "lHip": c + 0.15 * side, "rHip": c - 0.15 * side, "lShoulder": c + 0.2 * side,
        "rShoulder": c - 0.2 * side, "neck": c, "nose": c + 0.1 * f,
    }  # fmt: skip


U = np.array([1.0, 0.0])


def test_3d_turn_toward_the_target_starts_the_clock():
    # facing away, then turning toward +x at 300 deg/s from 0.6 s
    lat, cen = reaction.onset_3d(
        body(lambda t: 150.0 - 300.0 * np.clip(t - 0.6, 0, 0.5)), U, 25, Cfg
    )
    assert not cen and 0.45 <= lat <= 0.75


def test_3d_turning_away_does_not_count_and_still_is_censored():
    away = reaction.onset_3d(body(lambda t: 10.0 + 200.0 * np.clip(t - 0.3, 0, 0.8)), U, 25, Cfg)
    assert away[1]
    still = reaction.onset_3d(body(lambda t: 0.0 * t), U, 25, Cfg)
    assert still[1] and still[0] == pytest.approx(1.48)


def test_3d_acceleration_starts_the_clock_and_turn_precedes_run():
    run = lambda t: 2.5 * np.clip(t - 0.8, 0, None) ** 2  # noqa: E731
    lat, cen = reaction.onset_3d(body(lambda t: 0.0 * t, run), U, 25, Cfg)
    assert not cen and 0.6 <= lat <= 1.0
    turn_then_run = body(lambda t: 150.0 - 300.0 * np.clip(t - 0.3, 0, 0.5), run)
    assert reaction.onset_3d(turn_then_run, U, 25, Cfg)[0] < lat


def test_3d_sparse_joints_give_none():
    b = body(lambda t: 0.0 * t)
    b["lHip"][:25] = np.nan
    assert reaction.onset_3d(b, U, 25, Cfg) is None


def test_3d_hip_gaps_are_filled():
    b = body(lambda t: 0.0 * t)
    b["lHip"][5:8] = np.nan
    assert reaction.onset_3d(b, U, 25, Cfg) is not None
