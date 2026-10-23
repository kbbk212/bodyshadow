"""Phase 7e: PCOE variants (position / team-match removal) and the decision ladder."""

import numpy as np
import polars as pl
import pytest

from scripts.pcoe_eval import player_matches, verdict


def test_variants_remove_position_and_team_match():
    # two matches, two teams, two positions; player 1 is +2 m worse than his team-mates every time
    rows, resid = [], []
    for m in (1, 2):
        for team, pos, pids in ((10, "A", (1, 2)), (20, "B", (3, 4))):
            for p in pids:
                for _ in range(12):
                    rows.append((m, p, team, pos))
                    resid.append(5.0 * (team == 10) + 2.0 * (p == 1) + m)
    df = pl.DataFrame(rows, schema=["match_id", "player_id", "team_id", "position_group"],
                      orient="row")  # fmt: skip
    pm = player_matches(df, np.array(resid), min_units=10)
    one = pm.filter(pl.col("player_id") == 1)
    two = pm.filter(pl.col("player_id") == 2)
    # (c): team-match mean removed, then position centred -> player 1 is +1, player 2 is -1
    assert one["c"].to_list() == pytest.approx([1.0, 1.0])
    assert two["c"].to_list() == pytest.approx([-1.0, -1.0])
    # (b): position centred only, so the match level (+1 per match) remains in a and b alike
    assert (one["b"] - two["b"]).to_list() == pytest.approx([2.0, 2.0])


def test_min_units_filter():
    df = pl.DataFrame({"match_id": [1] * 5, "player_id": [1] * 5, "team_id": [10] * 5,
                       "position_group": ["A"] * 5})  # fmt: skip
    assert player_matches(df, np.zeros(5), min_units=10).height == 0


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [(True, True, "individual performance candidate"), (True, False, "team-or-player"),
     (False, True, "not stable"), (False, False, "not stable")],
)  # fmt: skip
def test_ladder(b, c, expected):
    assert verdict({"b": {"passes": b}, "c": {"passes": c}})["verdict"] == expected
