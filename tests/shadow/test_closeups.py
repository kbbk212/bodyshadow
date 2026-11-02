"""Phase 7k: close-range moments fire once per approach; the negative control reads only the past."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.shadow import closeups, engage

HOME, AWAY = 1, 2
ROSTER = pl.DataFrame(
    {"player_id": [10, 11, 20, 29], "team_id": [HOME, HOME, AWAY, AWAY], "is_gk": [False, False, False, True]},
    schema_overrides={"player_id": pl.Int32, "team_id": pl.Int32},
)  # fmt: skip


def track(dist_of_frame) -> pl.DataFrame:
    """Carrier 10 at the origin; defender 20 at `dist_of_frame(f)` m; teammate 11 and keeper 29 at 1 m."""
    rows = []
    for f in range(0, 100, 2):
        rows += [
            (f, 10, 0, 0),
            (f, 20, int(dist_of_frame(f) * 100), 0),
            (f, 11, 100, 0),
            (f, 29, 100, 0),
        ]
    return pl.DataFrame(rows, schema={"frame": pl.Int32, "player_id": pl.Int32, "x_cm": pl.Int16, "y_cm": pl.Int16}, orient="row")  # fmt: skip


POSS = pl.DataFrame(
    {"frame": list(range(0, 100, 2)), "carrier_id": [10] * 50, "attacking_team_id": [HOME] * 50, "period": [1] * 50},
    schema_overrides={"frame": pl.Int32, "carrier_id": pl.Int32, "attacking_team_id": pl.Int32, "period": pl.Int8},
)  # fmt: skip


def test_fires_once_per_approach_and_never_for_teammates_or_keepers():
    stays = closeups.close_moments(POSS, track(lambda f: 2.0), ROSTER, 3.0, 20)
    assert stays["frame"].to_list() == [0] and stays["player_id"].to_list() == [20]


def test_returns_after_the_gap_fire_again():
    away = lambda f: 2.0 if f < 10 or f >= 40 else 20.0  # noqa: E731
    assert closeups.close_moments(POSS, track(away), ROSTER, 3.0, 20)["frame"].to_list() == [0, 40]
    brief = lambda f: 2.0 if f < 10 or f >= 20 else 20.0  # noqa: E731
    assert closeups.close_moments(POSS, track(brief), ROSTER, 3.0, 20)["frame"].to_list() == [0]


def test_possession_frames_shared_frame_goes_to_the_earlier():
    ev = pl.DataFrame(
        {"event_type": ["player_possession"] * 2 + ["passing_option"], "player_id": [1, 2, 3], "team_id": [HOME, HOME, HOME],
         "period": [1, 1, 1], "frame_start": [1, 4, 0], "frame_end": [4, 8, 8]},
        schema_overrides={"player_id": pl.Int32, "team_id": pl.Int32, "period": pl.Int8, "frame_start": pl.Int32, "frame_end": pl.Int32},
    )  # fmt: skip
    out = closeups.possession_frames(ev, 2).sort("frame")
    assert out["frame"].to_list() == [2, 4, 6, 8]
    assert out["carrier_id"].to_list() == [1, 1, 2, 2]


def labels(team_of) -> engage.LabelIndex:
    rows = [(f, 7, 3, team_of(f), f * 50) for f in range(0, 100, 2)]
    df = pl.DataFrame(rows, schema={"frame": pl.Int32, "sequence_id": pl.Int32, "possession_id": pl.Int32,
                                    "attacking_team_id": pl.Int32, "ball_x_cm": pl.Int16}, orient="row")  # fmt: skip
    return engage.label_index(df, 2)


def test_progress_before_walks_back_only_while_the_team_holds(tmp_cfg):
    idx = labels(lambda f: HOME)
    out = closeups.progress_before(idx, np.array([40]), np.array([HOME]), 2.0, tmp_cfg)
    assert out[0] == pytest.approx(20 * 0.5)  # 2 s = 20 frames at 0.5 m per frame
    cut = labels(lambda f: HOME if f >= 34 else AWAY)
    out = closeups.progress_before(cut, np.array([40]), np.array([HOME]), 2.0, tmp_cfg)
    assert out[0] == pytest.approx(6 * 0.5)
    first = closeups.progress_before(cut, np.array([34]), np.array([HOME]), 2.0, tmp_cfg)
    assert np.isnan(first[0])  # no earlier frame of that team


def test_shot_within_window_and_team():
    shots = pl.DataFrame({"frame": [50], "team_id": [HOME]})
    out = closeups.shot_within(
        np.array([40, 50, 40, 45]), np.array([HOME, HOME, AWAY, HOME]), shots, 10
    )
    assert out.tolist() == [True, False, False, True]
