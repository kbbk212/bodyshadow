"""Phase 7d: press instants, the forward lane, presser crediting and the measured-width null rule."""

import polars as pl
import pytest

from bodyshadow.shadow import press


def engagements() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "event_id": ["e1", "e2", "e3", "e4"],
            "period": [1, 1, 1, 1],
            "player_id": [20, 21, 20, 22],
            "carrier_id": [10, 10, 11, 10],
            "possession_id": [3, 3, 4, 5],
            "subtype": ["pressure", "other", "pressing", "pressure"],
            "drop_reason": [None, None, None, "no_facing"],
        },
        schema_overrides={"period": pl.Int8, "player_id": pl.Int32, "carrier_id": pl.Int32,
                          "possession_id": pl.Int32, "drop_reason": pl.String},
    )  # fmt: skip


def events() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "event_id": ["e1", "e2", "e3", "e4", "p1", "p2"],
            "event_type": ["on_ball_engagement"] * 4 + ["player_possession"] * 2,
            "frame_start": [101, 105, 200, 300, 95, 190],
            "associated_player_possession_event_id": ["p1", "p1", "p_missing", "p1", None, None],
            "end_type": [None] * 4 + ["pass", "clearance"],
            "player_targeted_id": [None] * 4 + [12, None],
        },
        schema_overrides={"frame_start": pl.Int32, "player_targeted_id": pl.Int32},
    )


ROSTER = pl.DataFrame(
    {"player_id": [10, 11, 12, 20, 21, 22], "team_id": [1, 1, 1, 2, 2, 2]},
    schema_overrides={"player_id": pl.Int32, "team_id": pl.Int32},
)


def test_press_instants_join_and_subtypes(tmp_cfg):
    inst = press.press_instants(engagements(), events(), ROSTER, tmp_cfg)
    assert inst["event_id"].to_list() == ["e1", "e3"]  # `other` and dropped units excluded
    e1 = inst.row(0, named=True)
    assert e1["frame"] == 101 and e1["attacking_team_id"] == 1 and e1["presser_id"] == 20
    assert e1["linked"] and e1["ends_in_pass"] and e1["target_id"] == 12
    e3 = inst.row(1, named=True)
    assert not e3["linked"] and not e3["ends_in_pass"] and e3["target_id"] is None
    arm = press.press_instants(engagements(), events(), ROSTER, tmp_cfg, arm=True)
    assert arm["event_id"].to_list() == ["e1", "e2", "e3"]


def lanes(forward) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": [1] * len(forward),
            "event_id": ["e1"] * len(forward),
            "receiver_id": list(range(11, 11 + len(forward))),
            "forward_m": forward,
        },
        schema_overrides={"match_id": pl.Int32, "receiver_id": pl.Int32, "forward_m": pl.Float32},
    )


def test_forward_lane_is_max_forward_ahead_only():
    out = press.mark_forward_lane(lanes([5.0, 20.0, -30.0]))
    assert out["is_forward_lane"].to_list() == [False, True, False]
    none_ahead = press.mark_forward_lane(lanes([-5.0, -1.0]))
    assert not none_ahead["is_forward_lane"].any()


def shadow(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"match_id": pl.Int32, "event_id": pl.String, "receiver_id": pl.Int32,
                "player_id": pl.Int32, "is_presser": pl.Boolean, "perp_dist_m": pl.Float32,
                "width_measured_m": pl.Float32},
        orient="row",
    )  # fmt: skip


def test_crediting_body_vs_dot_and_null_rule(tmp_cfg):
    ln = press.mark_forward_lane(lanes([5.0, 20.0]))  # receiver 12 is the forward lane
    sh = shadow([
        (1, "e1", 12, 20, True, 0.40, 0.70),   # presser 0.40 m off: the 0.30 m dot misses, body closes
        (1, "e1", 11, 21, False, 0.10, None),  # another defender right on lane 11
    ])  # fmt: skip
    dot = press.lane_flags(ln, sh, 0.30, tmp_cfg)
    body = press.lane_flags(ln, sh, "width_measured_m", tmp_cfg)
    f_dot = dot.filter(pl.col("receiver_id") == 12).row(0, named=True)
    f_body = body.filter(pl.col("receiver_id") == 12).row(0, named=True)
    assert f_dot["closed_by_presser"] is False and f_body["closed_by_presser"] is True
    other = dot.filter(pl.col("receiver_id") == 11).row(0, named=True)
    assert other["closed_by_other"] is True and other["closed_by_presser"] is False
    inst = press.instant_flags(body).row(0, named=True)
    assert inst["has_forward_lane"] and inst["fwd_closed_presser"] is True
    # the presser on the forward lane with an unusable body: not judged, null, never "open"
    sh_null = shadow([(1, "e1", 12, 20, True, 0.40, None)])
    f_null = press.lane_flags(ln, sh_null, "width_measured_m", tmp_cfg)
    row = f_null.filter(pl.col("receiver_id") == 12).row(0, named=True)
    assert row["closed_by_presser"] is None and row["presser_judged"] is False


def test_no_forward_lane_instant(tmp_cfg):
    ln = press.mark_forward_lane(lanes([-5.0]))
    flags = press.lane_flags(ln, shadow([]), 0.30, tmp_cfg)
    inst = press.instant_flags(flags).row(0, named=True)
    assert inst["has_forward_lane"] is False and inst["fwd_closed_presser"] is None


@pytest.mark.parametrize("w", [0.30, 0.50])
def test_dot_width_monotone(tmp_cfg, w):
    ln = press.mark_forward_lane(lanes([5.0]))
    sh = shadow([(1, "e1", 11, 20, True, 0.30, 0.6)])
    closed = press.lane_flags(ln, sh, w, tmp_cfg)["closed_by_presser"][0]
    assert closed is (w / 2 + 0.11 > 0.30)
