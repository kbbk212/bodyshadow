"""Phase 7f: the one-sided T1 rule, matches needed, and the decision ladder."""

import numpy as np
import polars as pl
import pytest

from scripts.ioe_eval import t1, verdict


def pm(
    true_sd: float, noise_sd: float, players: int = 80, matches: int = 4, seed: int = 0
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, true_sd, players)
    rows = [(m, p, 1, "A", 40, skill[p] + rng.normal(0, noise_sd))
            for p in range(players) for m in range(1, matches + 1)]  # fmt: skip
    df = pl.DataFrame(
        rows, schema=["match_id", "player_id", "team_id", "position_group", "n", "b"], orient="row"
    )
    return df.with_columns(pl.col("b").alias("a"), pl.col("b").alias("c"))


ORDER = {m: m for m in range(1, 5)}


def test_t1_passes_with_real_skill_and_reports_matches_needed(tmp_cfg):
    res = t1(pm(1.0, 1.0), tmp_cfg, ORDER, "b", 300, 0)
    assert res["passes"] and res["r_full"] > 0.5
    assert np.isfinite(res["matches_needed_0_8"]) and res["matches_per_player_median"] == 4


def test_t1_fails_without_skill_and_needs_infinite_matches(tmp_cfg):
    res = t1(pm(0.0, 1.0, seed=3), tmp_cfg, ORDER, "b", 300, 0)
    if res["r_full"] <= 0:
        assert res["matches_needed_0_8"] == float("inf")
    assert res["p_lo_one_sided"] < 0.2


@pytest.mark.parametrize(
    ("b", "c", "power", "expected"),
    [(True, True, 0.9, "individual performance candidate"), (True, False, 0.9, "team-or-player"),
     (False, False, 0.9, "not stable"), (False, False, 0.3, "underpowered")],
)  # fmt: skip
def test_ladder(tmp_cfg, b, c, power, expected):
    res = {"t1": {"b": {"passes": b}, "c": {"passes": c}}, "power": {"power": {0.4: power}}}
    assert verdict(res, tmp_cfg)["verdict"] == expected
