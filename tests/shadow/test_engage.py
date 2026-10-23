"""Phase 7c: engagement units, the carrier's progress, drop rules, placebo and the O10 guard."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.io.schemas import Engagements
from bodyshadow.shadow import engage

HOME, AWAY = 1, 2
STEP = 2


def labels(n: int = 60, team=HOME, ball=lambda f: f * 0.5, overrides=None) -> pl.DataFrame:
    """5 Hz labels on even frames 0..2n-2; ball x in metres (normalised)."""
    rows = []
    for f in range(0, 2 * n, STEP):
        t, b = team, ball(f)
        if overrides and f in overrides:
            t, b = overrides[f]
        rows.append((f, None if t is None else 7, None if t is None else 3, t,
                     None if t is None else (AWAY if t == HOME else HOME),
                     None if b is None else int(round(b * 100))))  # fmt: skip
    return pl.DataFrame(
        rows,
        schema={"frame": pl.Int32, "sequence_id": pl.Int32, "possession_id": pl.Int32,
                "attacking_team_id": pl.Int32, "defending_team_id": pl.Int32,
                "ball_x_cm": pl.Int16},
        orient="row",
    )  # fmt: skip


def test_unit_frame_is_nearest_even_frame_ties_earlier():
    f = pl.DataFrame({"f": [100, 101, 102, 103]})
    assert f.select(engage.unit_frame(pl.col("f"), 2))["f"].to_list() == [100, 100, 102, 102]


def test_progress_full_horizon_and_signed(tmp_cfg):
    idx = engage.label_index(labels(), STEP)
    # 5 s = 25 grid steps = 50 frames; ball moves 0.5 m per frame -> 25 m
    prog, trunc = engage.ball_progress(idx, np.array([10]), np.array([HOME]), 5.0, tmp_cfg)
    assert prog[0] == pytest.approx(25.0) and not trunc[0]
    back = engage.label_index(labels(ball=lambda f: -f * 0.2), STEP)
    prog, _ = engage.ball_progress(back, np.array([10]), np.array([HOME]), 5.0, tmp_cfg)
    assert prog[0] == pytest.approx(-10.0)  # the ball going back is negative progress


def test_progress_truncated_at_possession_change_and_stoppage(tmp_cfg):
    change = engage.label_index(labels(overrides={20: (AWAY, 10.0)}), STEP)
    prog, trunc = engage.ball_progress(change, np.array([10]), np.array([HOME]), 5.0, tmp_cfg)
    assert trunc[0] and prog[0] == pytest.approx(18 * 0.5 - 10 * 0.5)  # last HOME frame is 18
    stop = engage.label_index(labels(overrides={16: (None, None)}), STEP)
    prog, trunc = engage.ball_progress(stop, np.array([10]), np.array([HOME]), 5.0, tmp_cfg)
    assert trunc[0] and prog[0] == pytest.approx(14 * 0.5 - 10 * 0.5)


def test_progress_truncated_at_period_end_missing_frames(tmp_cfg):
    lab = labels().filter(~pl.col("frame").is_between(30, 50))  # half-time: frames absent
    prog, trunc = engage.ball_progress(
        engage.label_index(lab, STEP), np.array([10]), np.array([HOME]), 5.0, tmp_cfg
    )
    assert trunc[0] and prog[0] == pytest.approx(28 * 0.5 - 10 * 0.5)


def test_progress_ball_gap_and_label_mismatch(tmp_cfg):
    gap = engage.label_index(labels(overrides={10: (HOME, None)}), STEP)
    prog, _ = engage.ball_progress(gap, np.array([10]), np.array([HOME]), 5.0, tmp_cfg)
    assert prog[0] == pytest.approx(60 * 0.5 - 12 * 0.5)  # f0 ball from frame 12 (0.2 s later)
    far = engage.label_index(labels(overrides={f: (HOME, None) for f in range(10, 20, 2)}), STEP)
    prog, _ = engage.ball_progress(far, np.array([10]), np.array([HOME]), 5.0, tmp_cfg)
    assert np.isnan(prog[0])  # nearest ball 1 s away > ball_gap_s
    prog, _ = engage.ball_progress(gap, np.array([10]), np.array([AWAY]), 5.0, tmp_cfg)
    assert np.isnan(prog[0])  # f0 label is not the carrier's team


def test_lost_within_window(tmp_cfg):
    idx = engage.label_index(labels(overrides={24: (AWAY, 1.0)}), STEP)
    lost = engage.lost_within(idx, np.array([10, 24]), np.array([AWAY, AWAY]), 3.0, tmp_cfg)
    assert lost.tolist() == [True, False]  # the window excludes f0 itself
    late = engage.label_index(labels(overrides={50: (AWAY, 1.0)}), STEP)
    assert not engage.lost_within(late, np.array([10]), np.array([AWAY]), 3.0, tmp_cfg)[0]


def test_provider_field_guard():
    engage.assert_no_provider_fields(["facing_cos", "dist_carrier_m", "goal_side"])
    for bad in ("force_backward", "goal_side_start", "beaten_by_movement", "xloss_player_start"):
        with pytest.raises(ValueError, match="O10"):
            engage.assert_no_provider_fields(["facing_cos", bad])


# --------------------------------------------------------------------------- one synthetic match

PLAYERS = pl.DataFrame(
    {
        "player_id": [10, 11, 20, 21, 22, 23, 29],
        "team_id": [HOME, HOME, AWAY, AWAY, AWAY, AWAY, AWAY],
        "is_gk": [False, False, False, False, False, False, True],
        "position_group": ["Midfield", "Forward", "Midfield", "Central Defender", "Wide", "Full Back",
                           "Goalkeeper"],
    },
    schema_overrides={"player_id": pl.Int32, "team_id": pl.Int32},
)  # fmt: skip


def events() -> pl.DataFrame:
    rows = [  # event_id, subtype, frame_start, engager, carrier
        ("e_ok", "pressure", 21, 20, 10),  # f0 = 20
        ("e_gk", "pressing", 21, 29, 10),  # keeper
        ("e_same", "pressing", 21, 11, 10),  # carrier's own teammate
        ("e_unusable", "pressure", 21, 23, 10),  # engager not usable at f0
        ("e_other", "other", 21, 21, 10),  # the arm subtype: kept as a candidate
        ("e_none", "something_else", 21, 21, 10),  # not a unit at all
        ("e_label", "pressure", 120, 20, 10),  # f0 labelled with the other team
    ]
    return pl.DataFrame(
        [(eid, "on_ball_engagement", st, 1, fs, eng, AWAY, car, False) for eid, st, fs, eng, car in rows],
        schema={"event_id": pl.String, "event_type": pl.String, "event_subtype": pl.String,
                "period": pl.Int8, "frame_start": pl.Int32, "player_id": pl.Int32,
                "team_id": pl.Int32, "player_in_possession_id": pl.Int32,
                "force_backward": pl.Boolean},
        orient="row",
    )  # fmt: skip


def match_data(dirs_sign: int = 1) -> engage.MatchData:
    frames = list(range(0, 200, 2))
    defenders = [  # player, x, y (normalised); carrier sits at (10, 0)
        (20, 12.0, 0.0),  # engager, 2 m
        (21, 15.0, 0.0),  # 5 m: too close for the placebo
        (22, 10.0, 9.0),  # 9 m: the placebo
        (23, 30.0, 0.0),  # 20 m, unusable
    ]
    feats = pl.DataFrame(
        [(f, p, AWAY, x, y, 10.0, 0.0, 1.0, 2, 0.1) for f in frames for p, x, y in defenders],
        schema={"frame": pl.Int32, "player_id": pl.Int32, "team_id": pl.Int32, "x_m": pl.Float32,
                "y_m": pl.Float32, "ball_x_m": pl.Float32, "ball_y_m": pl.Float32,
                "closing_speed_ball": pl.Float32, "n_def_between_ball_goal": pl.Int8,
                "ball_base_value": pl.Float32},
        orient="row",
    )  # fmt: skip
    pred = feats.select(
        "frame",
        "player_id",
        (pl.col("player_id") != 23).alias("usable"),
        pl.when(pl.col("player_id") != 23).then(0.9).cast(pl.Float32).alias("facing_cos_hat"),
        pl.lit(0.7, pl.Float32).alias("width_hat"),
    )
    lab = labels(n=100, overrides={120: (AWAY, 0.0)})
    raw = float(dirs_sign)
    track = pl.DataFrame(
        [(1, f, 10, int(10.0 * raw * 100), 0, True) for f in range(0, 200)],
        schema={"period": pl.Int8, "frame": pl.Int32, "player_id": pl.Int32, "x_cm": pl.Int16,
                "y_cm": pl.Int16, "is_detected": pl.Boolean},
        orient="row",
    )  # fmt: skip
    meta = pl.DataFrame(
        {"match_id": [5], "home_team_id": [HOME], "away_team_id": [AWAY],
         "home_side_p1": ["left_to_right" if dirs_sign > 0 else "right_to_left"],
         "home_side_p2": ["right_to_left" if dirs_sign > 0 else "left_to_right"],
         "pitch_length_m": [105.0]},
    )  # fmt: skip
    seqs = pl.DataFrame({"sequence_id": [7], "phase_type": ["build_up"]})
    return engage.MatchData(5, events(), PLAYERS, lab, seqs, feats, pred, track, meta, None)


@pytest.mark.parametrize("sign", [1, -1])
def test_engagement_units_drop_rules_covariates_placebo(tmp_cfg, sign):
    out = engage.engagement_units(match_data(sign), tmp_cfg)
    Engagements.validate(out)
    reasons = dict(zip(out["event_id"], out["drop_reason"].cast(pl.String), strict=True))
    assert "e_none" not in reasons
    assert reasons["e_ok"] is None and reasons["e_other"] is None
    assert reasons["e_gk"] == reasons["e_same"] == "not_outfield_defender"
    assert reasons["e_unusable"] == "no_facing"
    assert reasons["e_label"] == "label_mismatch"
    ok = out.filter(pl.col("event_id") == "e_ok").row(0, named=True)
    # carrier normalised to its own attack in both directions: the engager is 2 m away, goal side
    assert ok["carrier_x_m"] == pytest.approx(10.0) and ok["dist_carrier_m"] == pytest.approx(2.0)
    assert ok["goal_side"] is True and ok["frame"] == 20
    assert ok["placebo_id"] == 22 and ok["placebo_dist_m"] == pytest.approx(9.0)
    assert ok["progress_m"] == pytest.approx(25.0) and ok["phase_type"] == "build_up"
    assert ok["position_group"] == "Midfield" and ok["facing_cos"] == pytest.approx(0.9)
