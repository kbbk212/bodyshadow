"""Phase 7l bridge: gates, the movement baseline, and that a body signal beats plain movement."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.surrogate import posture as sp


def rows(n=2000, seed=0, mode="speed") -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    speed = rng.uniform(0, 8, n)
    dist = rng.uniform(0, 15, n)  # a non-movement input the baseline cannot see
    accel = rng.normal(0, 1, n)
    target = 0.5 * speed if mode == "speed" else np.sin(dist)
    return pl.DataFrame(
        {
            "player_id": rng.integers(0, 20, n).astype(np.int32),
            "speed": speed,
            "dist_ball": dist,
            "accel_long": accel,
            "accel_lat": rng.normal(0, 1, n),
            "heading_ball_cos": rng.uniform(-1, 1, n),
            "heading_ball_sin": rng.uniform(-1, 1, n),
            "heading_valid": rng.random(n) < 0.9,
            "t": target + rng.normal(0, 0.1, n),
        }
    )


NAMES = ["speed", "dist_ball", "accel_long"]


def fold(mode, tmp_cfg):
    return sp.bridge_fold(
        rows(seed=1, mode=mode),
        rows(seed=2, mode=mode),
        rows(seed=3, mode=mode),
        "t",
        NAMES,
        tmp_cfg,
    )[0]


def test_movement_target_is_matched_by_the_baseline(tmp_cfg):
    r = fold("speed", tmp_cfg)
    assert r.r2 > 0.8 and r.r2_baseline > 0.8 and r.r2 - r.r2_baseline < 0.05


def test_other_structure_beats_the_baseline(tmp_cfg):
    r = fold("body", tmp_cfg)
    assert r.r2 > 0.8 and r.r2_baseline < 0.1
    assert r.gamma == pytest.approx(1.0, abs=0.2)


def test_baseline_handles_null_heading():
    d = rows(n=50).with_columns(pl.lit(None, pl.Float64).alias("heading_ball_cos"))
    assert np.isfinite(sp.motion_baseline(d, d, "t")).all()


def f(r2, base=0.0):
    return {"r2": r2, "r2_baseline": base}


def test_gates(tmp_cfg):
    folds = {
        "p1": [f(0.4), f(0.3)],                # transfers
        "p2": [f(0.4), f(0.1)],                # one direction fails
        "p3": [f(0.4, 0.38), f(0.3, 0.1)],     # movement in disguise
        "p7": [f(0.5), f(0.5)],
    }  # fmt: skip
    g = sp.gates(folds, tmp_cfg)
    assert g["g0"] and g["continuing"] == ["p1"] and not g["stop"]
    assert g["measures"]["p2"]["label"] == "does not transfer"
    assert g["measures"]["p3"]["label"] == "movement in disguise"


def test_facing_alone_does_not_continue_and_control_failure_is_flagged(tmp_cfg):
    g = sp.gates({"p1": [f(0.1), f(0.1)], "p7": [f(0.5), f(0.5)]}, tmp_cfg)
    assert g["stop"] and g["continuing"] == []
    bad = sp.gates({"p1": [f(0.4), f(0.4)], "p7": [f(0.1), f(0.5)]}, tmp_cfg)
    assert not bad["g0"]
