"""Phase 7b: possession instants, teammate lanes, the closing rule, widths and the per-defender rate."""

import numpy as np
import polars as pl
import pytest
from pose_synth import KP_NAMES, KPI, walk

from bodyshadow.shadow import cover
from bodyshadow.shadow.lane import Lane, lane_features

HOME, AWAY = 1, 2


def frame_xy(rows) -> pl.DataFrame:
    """`(player_id, team_id, is_gk, x, y, detected)` tuples -> the normalised frame table."""
    return pl.DataFrame(
        rows,
        schema={"player_id": pl.Int32, "team_id": pl.Int32, "is_gk": pl.Boolean,
                "x_m": pl.Float32, "y_m": pl.Float32, "detected": pl.Boolean},
        orient="row",
    )  # fmt: skip


def instant(**kw) -> dict:
    base = {"carrier_id": 10, "attacking_team_id": HOME, "ends_in_pass": False, "target_id": None,
            "ball_x_m": 0.0, "ball_y_m": 0.0, "ball_detected": True}  # fmt: skip
    return base | kw


SCENE = frame_xy(
    [
        (10, HOME, False, 0.0, 0.0, True),  # carrier, at the ball
        (11, HOME, False, 20.0, 0.0, True),  # 20 m lane along +x
        (12, HOME, False, 0.0, 15.0, False),  # 15 m lane along +y, undetected receiver
        (13, HOME, False, 2.0, 1.0, True),  # 2.2 m: shorter than min_pass_length_m
        (19, HOME, True, -40.0, 0.0, True),  # keeper: never a receiver
        (21, AWAY, False, 10.0, 0.25, True),  # on the +x lane, 0.25 m off it
        (22, AWAY, False, 10.0, 1.5, True),  # near the +x lane, 1.5 m off it
        (23, AWAY, False, -3.0, 0.0, True),  # behind the ball
        (24, AWAY, False, 25.0, 0.1, True),  # past the receiver
        (29, AWAY, True, 10.0, 0.0, True),  # their keeper, on the lane: never a lane defender
    ]
)


def lanes_and_defenders(cfg, scene=SCENE, **kw):
    lanes = cover.teammate_lanes(instant(**kw), scene, cfg)
    return lanes, cover.lane_defenders(lanes, scene, cfg)


def test_defender_on_lane_closes_it(tmp_cfg):
    _, d = lanes_and_defenders(tmp_cfg)
    on = d.filter(pl.col("receiver_id") == 11).sort("player_id")
    assert on["player_id"].to_list() == [21, 22]
    flags = on.select(cover.closed(pl.col("perp_dist_m"), 0.30, 0.11))
    assert flags.to_series().to_list() == [True, False]  # 0.25 < 0.26; 1.5 is not


def test_closed_iff_within_half_width_plus_ball():
    d = pl.DataFrame({"perp_dist_m": [0.25, 0.26, 0.27]})
    out = d.select(cover.closed(pl.col("perp_dist_m"), 0.30, 0.11)).to_series().to_list()
    assert out == [True, False, False]  # strict: d < w/2 + r = 0.26
    widths = pl.DataFrame({"perp_dist_m": [0.3, 0.3], "w": [0.5, None]})
    out = widths.select(cover.closed(pl.col("perp_dist_m"), pl.col("w"), 0.11)).to_series()
    assert out.to_list() == [True, None]  # a null width judges nothing


def test_monotone_in_width():
    rng = np.random.default_rng(0)
    d = pl.DataFrame({"perp_dist_m": rng.uniform(0, 2, 500).astype(np.float32)})
    prev = None
    for w in (0.2, 0.3, 0.5, 0.8, 1.2):
        now = d.select(cover.closed(pl.col("perp_dist_m"), w, 0.11)).to_series().to_numpy()
        if prev is not None:
            assert np.all(now >= prev)  # wider => superset
        prev = now


def test_behind_ball_or_past_receiver_not_on_lane(tmp_cfg):
    _, d = lanes_and_defenders(tmp_cfg)
    assert not d.filter(pl.col("player_id").is_in([23, 24])).height
    assert d["along"].min() > 0 and d["along"].max() < 1


def test_lanes_exclude_carrier_and_keepers(tmp_cfg):
    lanes, d = lanes_and_defenders(tmp_cfg)
    assert set(lanes["receiver_id"].to_list()) == {11, 12}  # not 10 (carrier), 19 (keeper), 13
    assert 29 not in d["player_id"].to_list()


def test_lane_length_bounds_from_passblock(make_cfg):
    cfg = make_cfg({"passblock.min_pass_length_m": 16.0})
    lanes, _ = lanes_and_defenders(cfg)
    assert lanes["receiver_id"].to_list() == [11]  # the 15 m lane is now too short
    cfg = make_cfg({"passblock.max_pass_length_m": 18.0})
    lanes, _ = lanes_and_defenders(cfg)
    assert lanes["receiver_id"].to_list() == [12]


def test_lane_geometry_matches_phase4_lane_features(tmp_cfg):
    rng = np.random.default_rng(3)
    dfd = rng.uniform(-5, 25, (40, 2)).astype(np.float32)
    origin, rcv = np.array([0.0, 0.0], np.float32), np.array([[20.0, 4.0]], np.float32)
    _, along, perp = cover.lane_geometry(origin, rcv, dfd)
    ref = lane_features(
        Lane.between(origin, rcv[0], 15.0), dfd, np.zeros_like(dfd), np.arange(40), tmp_cfg
    )
    assert np.allclose(along[0], ref["along"].to_numpy(), atol=1e-5)
    assert np.allclose(perp[0], ref["perp_dist_m"].to_numpy(), atol=1e-5)


def test_lane_columns_and_choice(tmp_cfg):
    lanes = cover.teammate_lanes(instant(ends_in_pass=True, target_id=12), SCENE, tmp_cfg)
    by = {r["receiver_id"]: r for r in lanes.iter_rows(named=True)}
    assert by[11]["lane_m"] == pytest.approx(20.0) and by[11]["forward_m"] == pytest.approx(20.0)
    assert by[12]["forward_m"] == pytest.approx(0.0)
    assert by[11]["receiver_pressure_m"] == pytest.approx(5.0, abs=1e-3)  # player 24 at (25, .1)
    assert (by[11]["chosen"], by[12]["chosen"]) == (False, True)
    assert by[12]["receiver_detected"] is False
    no_pass = cover.teammate_lanes(instant(), SCENE, tmp_cfg)
    assert no_pass["chosen"].null_count() == no_pass.height


# --------------------------------------------------------------------------- instants


def events_table(rows) -> pl.DataFrame:
    cols = {"match_id": pl.Int32, "event_id": pl.String, "event_type": pl.Categorical,
            "period": pl.Int8, "frame_start": pl.Int32, "frame_end": pl.Int32,
            "player_id": pl.Int32, "team_id": pl.Int32, "phase_index": pl.Int32,
            "end_type": pl.Categorical, "start_type": pl.Categorical,
            "game_interruption_before": pl.Categorical, "fully_extrapolated": pl.Boolean,
            "player_targeted_id": pl.Int32, "high_pass": pl.Boolean,
            "pass_outcome": pl.Categorical, "xpass_completion": pl.Float32}  # fmt: skip
    return pl.DataFrame(rows, schema=cols, orient="row")


EVENTS = events_table(
    [
        (1, "a", "player_possession", 1, 10, 15, 10, HOME, 0, "pass", "pass_reception", None,
         False, 11, None, "successful", 0.9),
        (1, "b", "player_possession", 1, 20, 21, 11, HOME, 0, "pass", "throw_in_reception", None,
         False, 12, None, "successful", 0.9),
        (1, "c", "player_possession", 1, 30, 37, 12, HOME, 0, "shot", "recovery", "corner_for",
         False, None, None, None, None),
        (1, "d", "player_possession", 1, 40, 45, 21, AWAY, 1, "possession_loss", "recovery", None,
         True, None, None, None, None),
        (1, "e", "player_possession", 1, 51, 55, 22, AWAY, 1, "pass", "pass_reception", None,
         False, 23, True, "unsuccessful", 0.2),
        (1, "f", "passing_option", 1, 51, 55, 23, AWAY, 1, None, None, None,
         None, None, None, None, None),
    ]
)  # fmt: skip


def test_restarts_and_fully_extrapolated_dropped(tmp_cfg):
    rows, counts = cover.candidate_instants(EVENTS, tmp_cfg, "possession_start")
    assert rows["event_id"].to_list() == ["a", "e"]  # b throw-in, c after a stoppage, d extrap.
    assert counts == {"possessions": 5, "not_restart": 3, "not_fully_extrapolated": 2,
                      "instants": 2}  # fmt: skip
    assert rows["frame"].to_list() == [10, 51]
    assert rows["target_id"].to_list() == [11, 23]
    moment, _ = cover.candidate_instants(EVENTS, tmp_cfg, "pass_moment")
    assert moment["frame"].to_list() == [15, 55]
    every, _ = cover.candidate_instants(EVENTS, tmp_cfg, "every_5hz")
    assert every["frame"].to_list() == [10, 12, 14, 52, 54]  # even frames inside each possession
    with pytest.raises(ValueError, match="instant"):
        cover.candidate_instants(EVENTS, tmp_cfg, "whenever")


def test_detected_rules(make_cfg):
    positions = pl.DataFrame(
        {"frame": [10, 51], "player_id": [10, 22], "x_m": [1.0, 2.0], "y_m": [0.0, 0.0],
         "detected": [True, False]},
        schema_overrides={"frame": pl.Int32, "player_id": pl.Int32},
    )  # fmt: skip
    cfg = make_cfg()
    kept, counts = cover.possession_instants(EVENTS, positions, pl.DataFrame(), cfg)
    assert kept["event_id"].to_list() == ["a"]  # e's carrier is not detected
    assert counts["carrier_in_tracking"] == 2 and counts["carrier_detected"] == 1
    assert kept["instant_id"].to_list() == [0]
    loose = make_cfg({"shadow.require_detected": {"carrier": False, "defender": True,
                                                  "receiver": False}})  # fmt: skip
    kept, _ = cover.possession_instants(EVENTS, positions.head(1), pl.DataFrame(), loose)
    assert kept["event_id"].to_list() == ["a"]  # e's carrier is missing from tracking altogether
    kept, _ = cover.possession_instants(EVENTS, positions, pl.DataFrame(), loose)
    assert kept["event_id"].to_list() == ["a", "e"]


def test_no_outcome_conditioned_columns(tmp_cfg):
    assert not set(cover.OUTCOME_CONDITIONED) & set(cover.EVENT_COLS)
    rows, _ = cover.candidate_instants(EVENTS, tmp_cfg)
    assert not set(cover.OUTCOME_CONDITIONED) & set(rows.columns)
    lanes = cover.teammate_lanes(instant(), SCENE, tmp_cfg)
    assert not set(cover.OUTCOME_CONDITIONED) & set(lanes.columns)
    # changing an outcome-conditioned field changes nothing downstream
    flipped = EVENTS.with_columns(
        pl.lit(None, pl.Boolean).alias("high_pass"),
        pl.lit("unsuccessful").cast(pl.Categorical).alias("pass_outcome"),
    )
    assert cover.candidate_instants(flipped, tmp_cfg)[0].equals(rows)


def test_exposure_counts_present_defenders_once_per_instant(tmp_cfg):
    scene = pl.concat([SCENE, frame_xy([(25, AWAY, False, None, None, None)])])
    exp = cover.exposure_rows(instant(), scene, np.array([0.0, 0.0], np.float32))
    assert sorted(exp["player_id"].to_list()) == [21, 22, 23, 24, 25]  # outfield opponents only
    assert exp["player_id"].n_unique() == exp.height
    gone = exp.filter(pl.col("player_id") == 25)
    assert gone["present"][0] is False and gone["detected"][0] is False
    assert exp.filter(pl.col("player_id") == 23)["dist_ball_m"][0] == pytest.approx(3.0)


def test_origin_falls_back_to_carrier(tmp_cfg):
    scene = SCENE.with_columns(
        pl.when(pl.col("player_id") == 10).then(pl.lit(1.0)).otherwise(pl.col("x_m")).alias("x_m")
    )
    lanes = cover.teammate_lanes(instant(ball_detected=False), scene, tmp_cfg)
    assert lanes["origin_is_carrier"].all()
    assert lanes.filter(pl.col("receiver_id") == 11)["lane_m"][0] == pytest.approx(19.0)
    lanes = cover.teammate_lanes(instant(), scene, tmp_cfg)
    assert not lanes["origin_is_carrier"].any()
    assert lanes.filter(pl.col("receiver_id") == 11)["lane_m"][0] == pytest.approx(20.0)
    arm = cover.teammate_lanes(instant(), scene, tmp_cfg, origin="carrier")
    assert arm["origin_is_carrier"].all()


# --------------------------------------------------------------------------- widths


def wide_stance_body(x: float, y: float) -> np.ndarray:
    """One synthetic body facing +x with its feet 0.7 m apart across y; `(1, K, 3)`."""
    kp = walk(1)[0][:1].copy()
    for part in ("Knee", "Ankle", "Heel", "BigToe", "SmallToe"):
        kp[0, KPI["l" + part], 1] = 0.35
        kp[0, KPI["r" + part], 1] = -0.35
    kp[0, :, 0] += x - kp[0, KPI["midHip"], 0]
    kp[0, :, 1] += y - kp[0, KPI["midHip"], 1]
    return kp


def test_measured_width_uses_lane_direction_and_ground_band(tmp_cfg):
    kp = wide_stance_body(10.0, 0.0)
    dirs = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)  # lane along +x, lane along +y
    band, full = cover.lane_widths(kp, KP_NAMES, np.array([0, 0]), dirs, tmp_cfg)
    # the stance spans y, so the body is wider across the +x lane; `union` counts the two legs, not
    # the 0.5 m gap between them (the Phase 3 capsule-union rule)
    assert band[0] > band[1] + 0.1
    assert 0.3 < band[0] < 0.7
    # raise the left arm sideways at shoulder height: wider at full height, not in the ground band
    up = kp.copy()
    up[0, KPI["lElbow"]] = up[0, KPI["lShoulder"]] + [0.0, 0.30, 0.0]
    up[0, KPI["lWrist"]] = up[0, KPI["lShoulder"]] + [0.0, 0.55, 0.0]
    band_up, full_up = cover.lane_widths(up, KP_NAMES, np.array([0]), dirs[:1], tmp_cfg)
    assert band_up[0] == pytest.approx(band[0], abs=1e-4)
    assert full_up[0] > full[0] + 0.15


def test_unusable_body_is_null_not_dot(tmp_cfg):
    kp = wide_stance_body(10.0, 0.0)
    kp[0, KPI["lHip"]] = np.nan  # a thigh endpoint: the Phase 2 rule fails
    dirs = np.array([[1.0, 0.0]], np.float32)
    band, full = cover.lane_widths(kp, KP_NAMES, np.array([0]), dirs, tmp_cfg)
    assert np.isnan(band[0]) and np.isnan(full[0])
    ok = wide_stance_body(10.0, 0.0)
    band, _ = cover.lane_widths(
        ok, KP_NAMES, np.array([0]), dirs, tmp_cfg, usable=np.array([False])
    )
    assert np.isnan(band[0])  # the pose_coverage half of the rule
    canon = cover.canonical_lane_widths(
        kp, KP_NAMES, np.array([0]), dirs, np.zeros(2, np.float32), tmp_cfg
    )
    assert np.isnan(canon[0])


def test_canonical_body_stands_at_pelvis_facing_ball(tmp_cfg):
    kp = wide_stance_body(10.0, 0.0)
    dirs = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    ball = np.array([0.0, 0.0], np.float32)  # the body faces -x, toward the ball
    canon = cover.canonical_lane_widths(kp, KP_NAMES, np.array([0, 0]), dirs, ball, tmp_cfg)
    assert np.all((canon > 0.2) & (canon < 0.5))
    # only the pelvis and the ball matter: a narrow measured stance gives the same canonical body
    narrow = walk(1)[0][:1].copy()
    narrow[0, :, 0] += 10.0 - narrow[0, KPI["midHip"], 0]
    same = cover.canonical_lane_widths(narrow, KP_NAMES, np.array([0, 0]), dirs, ball, tmp_cfg)
    assert np.allclose(same, canon, atol=1e-5)
    # turning the ball 90 degrees turns the body: the two lane widths swap
    side = np.array([10.0, -10.0], np.float32)
    turned = cover.canonical_lane_widths(kp, KP_NAMES, np.array([0, 0]), dirs, side, tmp_cfg)
    assert np.allclose(turned, canon[::-1], atol=1e-4)


def test_habit_calibration_two_folds():
    rows = pl.DataFrame(
        {"match_id": [1, 1, 2, 2], "width_measured_m": [0.6, 0.6, 0.9, 0.9],
         "projected_width_m": [0.8, 0.8, 1.0, 1.0]}
    )  # fmt: skip
    c = cover.habit_calibration(rows)
    assert c["c_1"] == pytest.approx(0.75) and c["c_2"] == pytest.approx(0.9)
    assert c["check_1_on_2"] == pytest.approx(0.75 * 2.0 / 1.8 - 1)
    assert c["check_2_on_1"] == pytest.approx(0.9 * 1.6 / 1.2 - 1)
    assert c["pooled"] == pytest.approx(3.0 / 3.6)
    nulls = rows.with_columns(pl.lit(None, pl.Float32).alias("projected_width_m"))
    with pytest.raises(ValueError):
        cover.habit_calibration(nulls)
    habits = pl.DataFrame({"match_id": [1], "player_id": [5], "width_hat_mean": [0.8]})
    assert cover.habit_widths(habits, 0.75)["width_habit_m"][0] == pytest.approx(0.6)


# --------------------------------------------------------------------------- rates


def test_per_player_match_rates(make_cfg):
    cfg = make_cfg({"shadow.min_possessions_per_match": 2})
    exposure = pl.DataFrame(
        {"match_id": [1] * 5, "instant_id": [0, 1, 2, 0, 1], "player_id": [7, 7, 7, 8, 8],
         "team_id": [2] * 5, "present": [True] * 5, "detected": [True, True, True, True, False],
         "dist_ball_m": [1.0] * 5}
    )  # fmt: skip
    shadow = pl.DataFrame(
        {"match_id": [1, 1, 1, 1], "instant_id": [0, 1, 1, 1], "receiver_id": [3, 3, 4, 3],
         "player_id": [7, 7, 7, 8], "along": [0.5] * 4, "perp_dist_m": [0.1, 0.4, 0.2, 0.1],
         "defender_detected": [True, True, True, False], "w": [0.9, 0.9, None, 0.9]}
    )  # fmt: skip
    out = cover.per_player_match(shadow, exposure, {"dot": 0.30, "body": pl.col("w")}, cfg)
    p7 = out.filter(pl.col("player_id") == 7).row(0, named=True)
    assert p7["possessions_faced"] == 3
    assert p7["lanes_closed_dot"] == 2 and p7["rate_dot"] == pytest.approx(2 / 3)
    assert p7["lanes_closed_body"] == 2 and p7["judged_body"] == 2  # 0.4 < 0.56; null skipped
    assert p7["qualifies"]
    p8 = out.filter(pl.col("player_id") == 8).row(0, named=True)
    assert p8["possessions_faced"] == 1 and p8["lanes_closed_dot"] == 0  # undetected: no credit
    assert not p8["qualifies"]
