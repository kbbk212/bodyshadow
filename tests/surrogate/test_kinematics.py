import numpy as np
import polars as pl
import pytest

from bodyshadow.surrogate.kinematics import deriv_window_frames, kinematics

CFG = {"deriv_window_s": 0.4, "heading_min_speed_mps": 0.5, "heading_hold_s": 1.0}


def _track(x: np.ndarray, y: np.ndarray, frames: np.ndarray | None = None, pid: int = 7):
    frames = np.arange(x.size) if frames is None else frames
    return pl.DataFrame(
        {
            "player_id": np.full(x.size, pid, np.int32),
            "period": np.ones(x.size, np.int8),
            "frame": frames.astype(np.int32),
            "x": x.astype(np.float32),
            "y": y.astype(np.float32),
        }
    )


def test_window_frames():
    assert deriv_window_frames(10, 0.4) == 5
    assert deriv_window_frames(25, 0.4) == 11
    assert deriv_window_frames(10, 0.1) == 5  # never below a quadratic's minimum


@pytest.mark.parametrize("fps", [10, 25])
def test_constant_velocity_recovered(fps):
    t = np.arange(3 * fps) / fps
    out = kinematics(_track(3.0 * t, -1.0 * t + 4.0), fps, CFG)
    assert np.allclose(out["vx"], 3.0, atol=1e-4)
    assert np.allclose(out["vy"], -1.0, atol=1e-4)
    assert np.allclose(out["ax"], 0.0, atol=1e-3)
    assert np.allclose(out["speed"], np.sqrt(10.0), atol=1e-4)
    assert np.allclose(out["heading_cos"], 3 / np.sqrt(10), atol=1e-5)
    assert np.allclose(out["heading_sin"], -1 / np.sqrt(10), atol=1e-5)
    assert out["heading_valid"].all()


def test_acceleration_split_along_and_across_heading():
    fps = 10
    t = np.arange(40) / fps
    out = kinematics(_track(2.0 * t + 0.5 * 1.0 * t**2, np.zeros_like(t)), fps, CFG)
    mid = out[10:30]
    assert np.allclose(mid["accel_long"], 1.0, atol=1e-3)  # speeding up along +x
    assert np.allclose(mid["accel_lat"], 0.0, atol=1e-3)


def test_heading_gated_when_slow():
    fps = 10
    moving = np.arange(20) / fps * 2.0  # 2 m/s along +x for 2 s
    x = np.concatenate([moving, np.full(40, moving[-1])])  # then stands still for 4 s
    out = kinematics(_track(x, np.zeros_like(x)), fps, CFG)
    assert out["heading_valid"][:15].all()
    assert not out["heading_valid"][25:].any()
    hc = out["heading_cos"].to_numpy()
    first_slow = int(np.flatnonzero(~out["heading_valid"].to_numpy())[0])
    held = hc[first_slow : first_slow + 10]
    assert np.allclose(held, 1.0)  # the last reliable heading, carried for heading_hold_s
    assert np.isnan(hc[first_slow + 11 :]).all()


def test_derivatives_do_not_cross_a_gap():
    fps = 10
    frames = np.r_[np.arange(0, 30), np.arange(33, 36)]  # a 3-frame gap, then a 3-frame run
    x = frames / fps * 2.0
    out = kinematics(_track(x, np.zeros_like(x), frames), fps, CFG)
    assert np.allclose(out["vx"][:30], 2.0, atol=1e-4)
    assert out["vx"][30:].is_nan().all()  # too short for the window: no derivative


def test_players_and_periods_are_separate_runs():
    fps = 10
    t = np.arange(20) / fps
    a = _track(t * 1.0, np.zeros_like(t), pid=1)
    b = _track(100.0 - t * 4.0, np.zeros_like(t), pid=2)
    out = kinematics(pl.concat([a, b]), fps, CFG).sort("player_id", "frame")
    assert np.allclose(out.filter(pl.col("player_id") == 1)["vx"], 1.0, atol=1e-4)
    assert np.allclose(out.filter(pl.col("player_id") == 2)["vx"], -4.0, atol=1e-4)
