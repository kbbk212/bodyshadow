"""Phase 4a: pass-lane geometry — the baseline features, tracking only."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.shadow.lane import SENTINEL_PERP_M, Lane, lane_features, pressure, select_slots

BALL = np.array([0.0, 0.0], dtype=np.float32)
RECEIVER = np.array([20.0, 0.0], dtype=np.float32)  # a 20 m pass along +x


def lane(v_pass: float = 15.0) -> Lane:
    return Lane.between(BALL, RECEIVER, v_pass)


def features(cfg, xy, v=None) -> pl.DataFrame:
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    v = np.zeros_like(xy) if v is None else np.asarray(v, dtype=np.float32).reshape(-1, 2)
    return lane_features(lane(), xy, v, np.arange(1, xy.shape[0] + 1), cfg)


def test_lane_axes():
    lz = lane()
    assert np.allclose(lz.u, [1.0, 0.0])
    assert np.allclose(lz.n, [0.0, 1.0])  # z_hat x u
    assert lz.length == pytest.approx(20.0)
    assert np.allclose(lz.direction3, [1.0, 0.0, 0.0])


def test_degenerate_lane_raises():
    with pytest.raises(ValueError, match="degenerate"):
        Lane.between(BALL, BALL, 15.0)


def test_perp_dist_on_segment(tmp_cfg):
    out = features(tmp_cfg, [[10.0, 2.0], [5.0, -3.0]])
    assert out["perp_dist_m"].to_list() == pytest.approx([2.0, 3.0])
    assert out["along"].to_list() == pytest.approx([0.5, 0.25])
    assert out["in_lane"].to_list() == [True, True]


def test_perp_dist_beyond_endpoint_uses_endpoint(tmp_cfg):
    out = features(tmp_cfg, [[-3.0, 4.0], [24.0, 3.0]])  # behind the ball, past the receiver
    assert out["perp_dist_m"].to_list() == pytest.approx([5.0, 5.0])  # 3-4-5 to each endpoint
    assert out["along"][0] < 0 and out["along"][1] > 1
    assert out["in_lane"].to_list() == [False, False]


def test_side_sign(tmp_cfg):
    out = features(tmp_cfg, [[10.0, 2.0], [10.0, -2.0]])
    assert out["side"].to_list() == [1, -1]


def test_margin_positive_when_defender_on_line(tmp_cfg):
    """A defender standing on the line has only reaction time to spend; the ball needs 0.67 s."""
    out = features(tmp_cfg, [[10.0, 0.0], [10.0, 9.0]])
    assert out["t_ball_s"][0] == pytest.approx(10.0 / 15.0)
    assert out["t_def_s"][0] == pytest.approx(float(tmp_cfg.passblock.reaction_s))
    assert out["margin_s"][0] > 0
    assert out["margin_s"][1] < 0  # 9 m away: no chance


def test_closing_speed_sign(tmp_cfg):
    """Positive closing = moving toward the line, whichever side the defender is on."""
    out = features(tmp_cfg, [[10.0, 2.0], [10.0, -2.0]], v=[[0.0, -3.0], [0.0, -3.0]])
    assert out["closing_mps"][0] == pytest.approx(3.0)
    assert out["closing_mps"][1] == pytest.approx(-3.0)


def test_reach_is_subtracted_before_the_run(tmp_cfg):
    reach, v_max = float(tmp_cfg.passblock.reach_m), float(tmp_cfg.passblock.v_max_mps)
    out = features(tmp_cfg, [[10.0, reach], [10.0, reach + v_max]])
    assert out["t_def_s"][0] == pytest.approx(float(tmp_cfg.passblock.reaction_s))
    assert out["t_def_s"][1] == pytest.approx(float(tmp_cfg.passblock.reaction_s) + 1.0)


def test_unknown_pass_speed_gives_null_margin(tmp_cfg):
    out = lane_features(
        Lane.between(BALL, RECEIVER, float("nan")),
        np.array([[10.0, 1.0]], dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32),
        np.array([1]),
        tmp_cfg,
    )
    assert out["margin_s"][0] is None and out["t_ball_s"][0] is None
    assert out["perp_dist_m"][0] == pytest.approx(1.0)  # geometry still works


def test_select_slots_orders_by_perp_and_pads(tmp_cfg):
    out = features(tmp_cfg, [[10.0, 3.0], [12.0, 1.0], [-5.0, 0.5]])  # the third is behind the ball
    slots = select_slots(out, k=3)
    assert slots["slot"].to_list() == [0, 1, 2]
    assert slots["player_id"].to_list() == [2, 1, -1]  # nearest the line first, then a sentinel
    assert slots["padded"].to_list() == [False, False, True]
    assert slots["perp_dist_m"][2] == pytest.approx(SENTINEL_PERP_M)


def test_select_slots_ties_are_deterministic(tmp_cfg):
    out = features(tmp_cfg, [[10.0, 1.0], [12.0, -1.0]])
    assert select_slots(out, k=2)["player_id"].to_list() == [1, 2]


def test_pressure_is_the_nearest_defender():
    xy = np.array([[3.0, 4.0], [10.0, 0.0]], dtype=np.float32)
    assert pressure(xy, BALL) == pytest.approx(5.0)
    assert np.isnan(pressure(np.zeros((0, 2), np.float32), BALL))


def test_lane_features_are_float32(tmp_cfg):
    out = features(tmp_cfg, [[10.0, 2.0]])
    for col in ("along", "perp_dist_m", "t_ball_s", "t_def_s", "margin_s", "closing_mps"):
        assert out[col].dtype == pl.Float32
