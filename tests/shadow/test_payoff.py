"""Phase 7c models: cluster-sum bootstrap, splines, the MDE, H2 leakage and the O10 guard."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.shadow import payoff


def synth_units(n: int = 1500, slope: float = 0.0, seed: int = 0, matches: int = 4) -> pl.DataFrame:
    """Kept units with every covariate; progress = covariates + `slope` x facing + cluster noise."""
    rng = np.random.default_rng(seed)
    poss = rng.integers(0, n // 3, n)
    mid = (poss % matches).astype(np.int32) + 1
    facing = np.clip(rng.normal(0.6, 0.3, n), -1, 1)
    x = rng.uniform(-50, 50, n)
    dist = rng.uniform(1, 10, n)
    noise = rng.normal(0, 6, n) + rng.normal(0, 3, n // 3 + 1)[poss]
    y = 2.0 + 0.1 * x - 0.5 * dist + slope * facing + noise
    return pl.DataFrame(
        {
            "match_id": mid,
            "player_id": (rng.integers(0, 30, n) + 100).astype(np.int32),
            "possession_id": poss.astype(np.int32),
            "drop_reason": [None] * n,
            "progress_m": y,
            "facing_cos": facing,
            "width_hat": rng.uniform(0.4, 1.0, n),
            "dist_carrier_m": dist,
            "goal_side": rng.random(n) < 0.7,
            "carrier_speed": rng.uniform(0, 8, n),
            "closing_speed": rng.normal(1, 1, n),
            "n_def_between": rng.integers(0, 6, n).astype(np.int8),
            "phase_type": rng.choice(["build_up", "create", "finish"], n),
            "subtype": rng.choice(["pressure", "pressing", "counter_press"], n),
            "position_group": rng.choice(["Midfield", "Full Back", "Center Forward"], n),
            "carrier_x_m": x,
            "carrier_y_m": rng.uniform(-34, 34, n),
        },
        schema_overrides={"drop_reason": pl.String},
    )


def test_rcs_basis_is_linear_beyond_the_outer_knots():
    knots = np.array([0.0, 1.0, 2.0, 3.0])
    x = np.array([4.0, 5.0, 6.0, 7.0])
    second_diff = np.diff(payoff.rcs_basis(x, knots), n=2, axis=0)
    assert np.allclose(second_diff, 0.0, atol=1e-9)
    assert payoff.rcs_basis(x, knots).shape == (4, 3)


def test_cluster_sum_bootstrap_matches_refitting(tmp_cfg):
    rows = payoff.analysis_rows(synth_units(slope=-5.0))
    d = payoff.design(rows, tmp_cfg)
    y = rows["progress_m"].to_numpy()
    codes, strata = payoff.cluster_codes(rows)
    W = payoff.cluster_weights(strata, 5, seed=1)
    j = d.col("facing_cos")
    point, boot = payoff.ClusterBoot(d.X, codes, W, j).coef(y)
    assert point == pytest.approx(payoff.ols(d.X, y)[j], rel=1e-8)
    for r in range(W.shape[0]):  # weight each row by its cluster's count, refit by lstsq
        w = np.sqrt(W[r][codes])
        ref = payoff.ols(d.X * w[:, None], y * w)[j]
        assert boot[r] == pytest.approx(ref, rel=1e-6, abs=1e-8)


def test_bootstrap_is_stratified_by_match():
    strata = np.array([1, 1, 1, 2, 2, 3])
    W = payoff.cluster_weights(strata, 50, seed=0)
    for s in (1, 2, 3):
        assert np.all(W[:, strata == s].sum(1) == (strata == s).sum())


def test_mde_recovers_a_planted_effect(tmp_cfg):
    rows = payoff.analysis_rows(synth_units(n=1500, slope=0.0, seed=3))
    res = payoff.mde(rows, tmp_cfg, effects=[0.0, 2.0], reps=40, boot_reps=200, seed=5)
    assert res["power"][2.0] >= 0.9  # 2 m per 0.1 cos is a huge effect here
    assert res["power"][0.0] <= 0.15
    assert res["median_recovered_coef"][2.0] == pytest.approx(-2.0, abs=0.5)


def test_h1_reports_per_tenth_of_cos(tmp_cfg):
    rows = payoff.analysis_rows(synth_units(n=2000, slope=-30.0, seed=4))
    res = payoff.h1(rows, tmp_cfg, reps=200)
    assert res["coef"] == pytest.approx(-3.0, abs=0.6) and res["hi"] < 0


def test_design_guards_provider_fields(tmp_cfg):
    rows = payoff.analysis_rows(synth_units(n=300)).with_columns(
        pl.lit(True).alias("force_backward")
    )
    with pytest.raises(ValueError, match="O10"):
        payoff.design(rows, tmp_cfg, ("force_backward",))


def test_h2_habit_never_reads_its_own_match(tmp_cfg):
    rows = payoff.analysis_rows(synth_units(n=1200, seed=6))
    resid = payoff.residuals(rows, tmp_cfg)
    players = rows["player_id"].unique().to_list()
    # the habit in match m is 100 * m: any leak of the own match shows up in the value
    habits = pl.DataFrame(
        [(m, p, 900.0, 100.0 * m) for m in range(1, 5) for p in players],
        schema={"match_id": pl.Int32, "player_id": pl.Int32, "covered_s": pl.Float64,
                "F": pl.Float64},
        orient="row",
    )  # fmt: skip
    out = payoff.h2_rows(rows, resid, habits, "F", tmp_cfg, min_covered_s=600)
    assert out.height > 0
    for r in out.iter_rows(named=True):
        others = [100.0 * m for m in range(1, 5) if m != r["match_id"]]
        assert r["habit"] == pytest.approx(np.mean(others))
    same = payoff.h2_rows(rows, resid, habits, "F", tmp_cfg, 600, other_only=False)
    assert (same["habit"] == 100.0 * same["match_id"]).all()


def test_h2_test_and_mdc():
    rng = np.random.default_rng(0)
    n = 120
    h = rng.normal(0, 1, n)
    df = pl.DataFrame(
        {"player_id": np.repeat(np.arange(40), 3), "habit": h, "R": -0.6 * h + rng.normal(0, 0.5, n),
         "position_group": rng.choice(["A", "B"], n)}
    )  # fmt: skip
    res = payoff.h2_test(df, reps=200, seed=1)
    assert res["position_removed"]["hi"] < 0 and res["n_players"] == 40
    assert 0.3 < payoff.h2_mdc(40) < 0.5
