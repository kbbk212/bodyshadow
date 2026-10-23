"""Phase 7f: release frame, intended path, margins, interception labels and the O13 guard."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.shadow import intercept


def ball_track(frames=range(0, 60), receiver_v=(0.0, 0.0)):
    """Ball leaves the passer (id 1, at 0,0) at frame 10 along +x at 10 m/s; receiver (id 2) at 20,0."""
    ball, track = [], []
    for f in frames:
        bx = 0.0 if f <= 10 else (f - 10) * 1.0  # 1 m per frame at 10 fps
        ball.append((f, int(bx * 100), 0, 10))
        track.append((f, 1, 0, 0, True))
        rx, ry = 20.0 + receiver_v[0] * f / 10, receiver_v[1] * f / 10
        track.append((f, 2, int(rx * 100), int(ry * 100), True))
    b = pl.DataFrame(
        ball,
        schema={"frame": pl.Int32, "x_cm": pl.Int16, "y_cm": pl.Int16, "z_cm": pl.Int16},
        orient="row",
    )
    t = pl.DataFrame(track, schema={"frame": pl.Int32, "player_id": pl.Int32, "x_cm": pl.Int16, "y_cm": pl.Int16,
                                    "is_detected": pl.Boolean}, orient="row")  # fmt: skip
    return b, t


def test_release_is_last_contact():
    b, t = ball_track()
    passes = pl.DataFrame({"pass_id": ["p"], "passer_id": [1], "frame_event": [12]},
                          schema_overrides={"passer_id": pl.Int32, "frame_event": pl.Int32})  # fmt: skip
    rel = intercept.release_frames(passes, b, t, 3)
    assert rel["release"][0] == 9  # earliest frame with the ball at the passer, within +/- 3


def test_geometry_speed_path_and_extrapolation(tmp_cfg):
    b, t = ball_track()
    fr = intercept.Frames(b, t)
    g = intercept.pass_geometry({"release": 10, "receiver_id": 2}, fr, tmp_cfg)
    assert g["reason"] is None and g["speed"] == pytest.approx(10.0)
    assert g["length"] == pytest.approx(20.0) and not g["lofted"]
    b2, t2 = ball_track(receiver_v=(0.0, 5.0))  # receiver running across at 5 m/s
    g2 = intercept.pass_geometry(
        {"release": 10, "receiver_id": 2}, intercept.Frames(b2, t2), tmp_cfg
    )
    assert g2["end"][1] > 9.0  # predicted ahead of the runner (y at release is 5 m)


def test_margin_on_path_far_and_reach(tmp_cfg):
    geom = {"B": np.array([0.0, 0.0]), "end": np.array([20.0, 0.0]), "speed": 10.0, "length": 20.0}
    xy = np.array([[10.0, 0.0], [10.0, 30.0], [10.0, 1.0]])
    m, along = intercept.margins(geom, xy, [0.7, 0.0], tmp_cfg)
    assert m[0, 0] > 0 and m[1, 0] < -2.0  # on the path vs 30 m away
    assert m[2, 0] > m[2, 1]  # more reach, larger margin
    # on the path, the best point is the furthest one still within reach: (10 + 0.7) / 20
    assert along[0] == pytest.approx(10.7 / 20, abs=0.5 / 20)


def test_label_next_and_guard():
    ev = pl.DataFrame(
        {"event_id": ["a", "b", "c"], "event_type": ["player_possession"] * 3, "period": [1, 1, 1],
         "event_index": [1, 2, 3], "start_type": ["pass_reception", "pass_interception", "recovery"],
         "player_id": [10, 20, 21], "frame_start": [100, 130, 200]},
        schema_overrides={"player_id": pl.Int32, "frame_start": pl.Int32},
    )  # fmt: skip
    lab = intercept.label_next(ev)
    a = lab.filter(pl.col("event_id") == "a").row(0, named=True)
    assert a["next_start_type"] == "pass_interception" and a["next_player_id"] == 20
    with pytest.raises(ValueError, match="O13"):
        intercept.assert_no_reception_point(["targeted_x_reception_cm"])
