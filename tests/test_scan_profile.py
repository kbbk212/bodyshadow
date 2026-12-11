"""7h follow-up: the per-player scanning profile (means, possession-resampled interval, position average)."""

import polars as pl

from bodyshadow.shadow.scan_profile import player_profile


def _rows():
    rows = []
    for pid, rate, group in ((1, 1, "CB"), (2, 0, "CB"), (3, 1, "FB")):
        for i in range(30):
            rows.append({"match_id": 7, "player_id": pid, "possession_id": i // 3, "position_group": group, "s": rate})  # fmt: skip
    rows.append({"match_id": 7, "player_id": 4, "possession_id": 0, "position_group": "FB", "s": 1})
    return pl.DataFrame(rows)


def test_means_interval_and_position_average():
    p = player_profile(_rows(), "s", min_moments=20, reps=200, seed=1).sort("player_id")
    assert p["player_id"].to_list() == [1, 2, 3]  # player 4 has too few moments
    assert p["mean"].to_list() == [1.0, 0.0, 1.0]
    assert (p["lo95"] <= p["mean"]).all() and (p["mean"] <= p["hi95"]).all()
    assert p.filter(pl.col("position_group") == "CB")["position_mean"].to_list() == [0.5, 0.5]
    assert p["vs_position"].to_list() == [0.5, -0.5, 0.0]
    assert p["possessions"].to_list() == [10, 10, 10]
