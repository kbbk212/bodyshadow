"""Phase 5b: ranking-stability metrics, the jitter radius, LHS draws."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.value.sensitivity import axis_range, lhs_draws, ranking_stability


def table(values, ranked=None):
    n = len(values)
    return pl.DataFrame(
        {
            "match_id": [1] * n,
            "player_id": list(range(n)),
            "xgppos_per90": values,
            "ranked": ranked or [True] * n,
        }
    )


def test_identical_rankings_rho_one():
    t = table([0.5, 0.1, 0.3, -0.2, 0.0, 0.8])
    out = ranking_stability(t, t, top_n=3)
    assert out == {"rho": pytest.approx(1.0), "top_overlap": 1.0, "median_rank_change": 0.0}


def test_reversed_rankings_rho_minus_one():
    vals = [0.5, 0.1, 0.3, -0.2, 0.0, 0.8]
    out = ranking_stability(table(vals), table([-v for v in vals]), top_n=3)
    assert out["rho"] == pytest.approx(-1.0)
    assert out["top_overlap"] == 0.0
    assert 0 < out["median_rank_change"] < len(vals)  # ranks are unsigned in polars: no wrap


def test_only_default_ranked_players_count():
    a = table([0.5, 0.4, 0.3, 9.0], ranked=[True, True, True, False])
    b = table([0.5, 0.4, 0.3, -9.0])
    assert ranking_stability(a, b, top_n=2)["rho"] == pytest.approx(1.0)


def test_joint_jitter_radius_matches_p90():
    from scripts.compute_xgppos import jitter

    rng = np.random.default_rng(0)
    err = np.full((20000, 1), 0.08, np.float32)
    kp = np.zeros((20000, 1, 3), np.float32)
    r = np.linalg.norm(jitter(kp, err, rng), axis=-1).ravel()
    assert np.mean(r <= 0.08) == pytest.approx(0.90, abs=0.01)
    nan_err = jitter(kp[:5], np.full((5, 1), np.nan, np.float32), rng)
    assert not nan_err.any()  # no stated error, no jitter


def test_axis_range_and_lhs():
    assert axis_range([0.5, 0.7, 0.9]) == (0.5, 0.9)
    assert axis_range(["single", "dual"]) == ("single", "dual")
    draws = lhs_draws({"a": (0.0, 1.0), "b": (10.0, 20.0)}, 50, seed=1)
    a = np.array([d["a"] for d in draws])
    assert len(draws) == 50 and a.min() >= 0 and a.max() <= 1
    # Latin hypercube: exactly one draw per tenth of each axis, five times over
    assert (np.bincount((a * 10).astype(int), minlength=10) == 5).all()
