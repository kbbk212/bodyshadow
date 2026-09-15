import polars as pl
import pytest

from bodyshadow.io import coords

META = {
    "home_team": {"id": 1},
    "away_team": {"id": 2},
    "home_team_side": ["right_to_left", "left_to_right"],
}


def test_flip_makes_attack_positive_x():
    d = coords.raw_directions(META)
    assert coords.attack_sign(d, 1, 1) == -1 and coords.attack_sign(d, 1, 2) == 1
    assert coords.attack_sign(d, 2, 1) == 1 and coords.attack_sign(d, 2, 2) == -1
    # home attacks -x in period 1: a home attacker moving toward -x ends up moving toward +x
    df = pl.DataFrame({"x": [10.0, 5.0], "y": [3.0, 3.0], "z": [1.0, 1.0]})
    out = coords.normalise_direction(df, coords.attack_sign(d, 1, 1))
    assert out["x"].to_list() == [-10.0, -5.0] and out["y"].to_list() == [-3.0, -3.0]


def test_flip_preserves_z_and_is_identity_for_plus():
    df = pl.DataFrame({"x": [1.0], "y": [2.0], "z": [1.8]})
    assert coords.normalise_direction(df, -1)["z"].to_list() == [1.8]
    assert coords.normalise_direction(df, 1).equals(df)


def test_pose_flips_with_tracking():
    df = pl.DataFrame({"x": [1.0], "y": [2.0], "jx": [1.2], "jy": [2.1]})
    out = coords.normalise_direction(df, -1, x_cols=("x", "jx"), y_cols=("y", "jy"))
    assert out.row(0) == (-1.0, -2.0, -1.2, -2.1)


def test_event_y_mirror_option():
    df = pl.DataFrame({"y_start_cm": [100], "y_end_cm": [-50]})
    assert coords.mirror_event_y(df, ("y_start_cm", "y_end_cm")).row(0) == (-100, 50)


def test_unknown_side_raises():
    with pytest.raises(ValueError):
        coords.raw_directions({**META, "home_team_side": ["north", "south"]})
