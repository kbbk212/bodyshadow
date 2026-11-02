"""Phase 7k: body-position measures on synthetic skeletons."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.io.joints import JOINTS
from bodyshadow.pose import posture

BASE = {  # metres; defender at the origin, the carrier along +x at 3 m; square: hips across y
    "midHip": (0.0, 0.0, 0.9), "lHip": (0.0, 0.15, 0.9), "rHip": (0.0, -0.15, 0.9),
    "lKnee": (0.0, 0.15, 0.5), "rKnee": (0.0, -0.15, 0.5), "lAnkle": (0.0, 0.2, 0.1),
    "rAnkle": (0.0, -0.2, 0.1), "lShoulder": (0.0, 0.2, 1.4), "rShoulder": (0.0, -0.2, 1.4),
    "neck": (0.0, 0.0, 1.5),
}  # fmt: skip


def row(
    joints=None, target=(3.0, 0.0), leg=0.9, face=(1.0, 0.0), rotate=0.0, sign=1
) -> pl.DataFrame:
    j = dict(BASE) | (joints or {})
    c, s = np.cos(rotate), np.sin(rotate)

    def rot(x, y):
        return sign * (c * x - s * y), sign * (s * x + c * y)

    data = {}
    for name in posture.JOINT_NAMES:
        x, y = rot(*j[name][:2])
        data |= {f"x_{name}": [x], f"y_{name}": [y], f"z_{name}": [j[name][2]]}
    tx, ty = rot(*target)
    fx, fy = rot(*face)
    return pl.DataFrame(data | {"tx": [tx], "ty": [ty], "leg_m": [leg], "fc": [fx], "fs": [fy]})


def m(*a, **k) -> dict:
    return posture.body_measures(row(*a, **k)).row(0, named=True)


def test_side_on_and_stagger():
    square = m()
    assert square["p1"] == pytest.approx(0.0, abs=1e-6) and square["p5"] == pytest.approx(
        0.0, abs=1e-6
    )
    side = m(
        {
            "lHip": (0.15, 0.0, 0.9),
            "rHip": (-0.15, 0.0, 0.9),
            "lAnkle": (0.2, 0.0, 0.1),
            "rAnkle": (-0.2, 0.0, 0.1),
        }
    )
    assert side["p1"] == pytest.approx(1.0) and side["p5"] == pytest.approx(1.0)  # fmt: skip


def test_crouch_scales_with_the_players_leg():
    assert m()["p2"] == pytest.approx(0.0, abs=1e-6)  # hips at full leg length
    low = {"midHip": (0.0, 0.0, 0.6)}
    assert m(low)["p2"] == pytest.approx(1 / 3, abs=1e-6)
    tall = {"midHip": (0.0, 0.0, 0.8)}
    assert m(tall, leg=1.2)["p2"] == pytest.approx(1 / 3, abs=1e-6)  # same bend, taller player


def test_lean_sign_width_twist_facing():
    forward = m({"neck": (0.3, 0.0, 1.3)})
    back = m({"neck": (-0.3, 0.0, 1.3)})
    assert forward["p3"] > 0 > back["p3"]
    assert m()["p4"] == pytest.approx(0.4 / 0.9)
    twisted = m({"lShoulder": (0.2, 0.0, 1.4), "rShoulder": (-0.2, 0.0, 1.4)})
    assert twisted["p6"] == pytest.approx(90.0) and m()["p6"] == pytest.approx(0.0, abs=1e-3)
    assert m()["p7"] == pytest.approx(1.0) and m(face=(-1.0, 0.0))["p7"] == pytest.approx(-1.0)


@pytest.mark.parametrize(("rotate", "sign"), [(0.7, 1), (2.1, 1), (0.0, -1), (1.3, -1)])
def test_invariant_to_rotation_and_attack_direction(rotate, sign):
    side = {"lHip": (0.1, 0.1, 0.9), "rHip": (-0.1, -0.1, 0.9), "neck": (0.2, 0.0, 1.4)}
    a, b = m(side), m(side, rotate=rotate, sign=sign)
    for k in ("p1", "p2", "p3", "p4", "p5", "p6", "p7"):
        assert a[k] == pytest.approx(b[k], abs=1e-5)


def test_missing_joint_is_null_not_zero():
    r = row().with_columns(pl.lit(None, pl.Float64).alias("x_lAnkle"))
    out = posture.body_measures(r).row(0, named=True)
    assert out["p4"] is None and out["p5"] is None and out["p1"] is not None


def test_wide_joints_and_leg_lengths():
    rows = [(10, 7, JOINTS.index(n), 100, 200, 90) for n in posture.JOINT_NAMES]
    pose = pl.DataFrame(
        rows, schema=["frame", "player_id", "kp", "x_cm", "y_cm", "z_cm"], orient="row"
    )
    w = posture.wide_joints(pose).row(0, named=True)
    assert w["x_midHip"] == pytest.approx(1.0) and w["z_neck"] == pytest.approx(0.9)
    med = pl.DataFrame({"player_id": [7] * 5, "bone": ["l_thigh", "r_thigh", "l_shank", "r_shank", "torso"],
                        "median_m": [0.5, 0.4, 0.4, 0.4, 0.6]})  # fmt: skip
    assert posture.leg_lengths(med)["leg_m"][0] == pytest.approx(0.85)


def test_still_changes_needs_consecutive_still_usable_frames():
    d = pl.DataFrame(
        {"frame": [0, 2, 4, 8], "player_id": [1] * 4, "speed": [0.1, 0.2, 0.1, 0.1],
         "usable": [True, True, True, True], **{p: [0.0, 1.0, 3.0, 9.0] for p in posture.MEASURES}}
    )  # fmt: skip
    out = posture.still_changes(d, 0.5, 2)
    assert out["p1"].to_list() == [1.0, 2.0]  # frame 8 is not consecutive
    moving = d.with_columns(pl.Series("speed", [0.1, 3.0, 0.1, 0.1]))
    assert posture.still_changes(moving, 0.5, 2).height == 0
