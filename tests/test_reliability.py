import numpy as np
import polars as pl
import pytest

from bodyshadow.metrics import icc
from bodyshadow.metrics import reliability as R


def _units(true: np.ndarray, n_units: int, noise: float, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    p = true.size
    return pl.DataFrame(
        {
            "player_id": np.repeat(np.arange(p), n_units),
            "order": np.tile(np.arange(n_units), p),
            "value": np.repeat(true, n_units) + rng.normal(0, noise, p * n_units),
            "weight": np.ones(p * n_units),
        }
    )


def test_spearman_brown_known_values():
    assert R.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert R.spearman_brown(0.0) == 0.0
    assert R.spearman_brown(1.0) == 1.0
    assert R.lengthening_for(0.8) == pytest.approx(1.0)
    assert R.lengthening_for(0.5) == pytest.approx(4.0)
    assert R.lengthening_for(-0.1) == float("inf")


def test_perfectly_stable_metric_gives_one():
    u = _units(np.linspace(0, 1, 40), 4, noise=0.0)
    res = R.reliability(u, min_weight=0, reps=200, halvings=20, seed=1)
    assert res["r_full"] == pytest.approx(1.0)
    assert res["random_mean"] == pytest.approx(1.0)


def test_pure_noise_gives_near_zero():
    u = _units(np.zeros(300), 4, noise=1.0)
    res = R.reliability(u, min_weight=0, reps=200, halvings=20, seed=2)
    assert abs(res["r_half"]) < 0.15
    assert res["r_full_lo"] < 0 < res["r_full_hi"]


def test_min_exposure_filter():
    u = _units(np.linspace(0, 1, 10), 4, noise=0.1).with_columns(
        pl.when(pl.col("player_id") < 3).then(0.1).otherwise(1.0).alias("weight")
    )
    h = R.halves(u, "odd_even", min_weight=1.5)
    assert h.height == 7 and h["player_id"].min() == 3
    assert R.halves(u, "odd_even", min_weight=0.0, min_units=5).height == 0  # 4 units each


def test_within_match_split_alternates_possessions():
    u = pl.DataFrame(
        {
            "player_id": [1] * 6,
            "order": [10, 3, 7, 1, 5, 9],
            "value": [6.0, 2, 4, 1, 3, 5],
            "weight": [1.0] * 6,
        }  # fmt: skip
    )
    h = R.halves(u, "odd_even")
    # by order: 1,3,5,7,9,10 -> values 1,2,3,4,5,6; A takes the 1st, 3rd, 5th
    assert h["a"][0] == pytest.approx((1 + 3 + 5) / 3)
    assert h["b"][0] == pytest.approx((2 + 4 + 6) / 3)
    rng = np.random.default_rng(0)
    hr = R.halves(u, "random", rng=rng)
    assert hr["n_a"][0] + hr["n_b"][0] == 6 and abs(hr["n_a"][0] - hr["n_b"][0]) <= 1


def test_across_match_requires_two_matches():
    u = pl.DataFrame({"player_id": [1, 2, 2], "order": [0, 0, 1], "value": [1.0, 2.0, 3.0],
                      "weight": [1.0, 1.0, 1.0]})  # fmt: skip
    assert R.halves(u, "odd_even")["player_id"].to_list() == [2]


def test_weighted_halves():
    u = pl.DataFrame({"player_id": [1] * 4, "order": [0, 1, 2, 3], "value": [1.0, 0.0, 3.0, 0.0],
                      "weight": [1.0, 1.0, 3.0, 1.0]})  # fmt: skip
    h = R.halves(u, "odd_even")
    assert h["a"][0] == pytest.approx((1 * 1 + 3 * 3) / 4)


def test_partial_correlation_removes_shared_driver():
    rng = np.random.default_rng(3)
    z = rng.normal(size=500)
    x = z + 0.1 * rng.normal(size=500)
    y = z + 0.1 * rng.normal(size=500)
    assert np.corrcoef(x, y)[0, 1] > 0.9
    assert abs(R.partial_corr(x, y, z)) < 0.15
    res = R.bootstrap_corr(x, y, 200, 0, z=z)
    assert res["lo"] < 0.1


def test_icc_recovers_simulated_variance_components():
    rng = np.random.default_rng(4)
    rows = []
    for t in range(12):
        team = rng.normal(0, np.sqrt(0.2))
        for p in range(10):
            player = rng.normal(0, np.sqrt(0.5))
            for _ in range(4):
                rows.append((t * 100 + p, t, team + player + rng.normal(0, np.sqrt(0.3))))
    df = pl.DataFrame(rows, schema=["player_id", "team_id", "value"], orient="row")
    res = icc.icc_mixed(df)
    assert res["method"] == "mixedlm"
    assert res["icc_player"] == pytest.approx(0.5, abs=0.12)
    assert res["icc_team"] == pytest.approx(0.2, abs=0.15)
    one = icc.icc_oneway(df)
    assert one["icc_player"] == pytest.approx(0.7, abs=0.1)  # player + team, not separable
