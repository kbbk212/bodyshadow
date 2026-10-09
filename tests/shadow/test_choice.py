"""Phase 7b: the pass-choice table, the conditional logit and its match-cluster bootstrap."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.metrics import scoring
from bodyshadow.shadow import choice

COVS = ["log_lane_m", "forward_m", "receiver_pressure_m", "receiver_detected"]


def synthetic_sets(n_sets: int, beta_shadow: float, seed: int = 0, n_matches: int = 10):
    """Choice sets of 4-10 lanes; the chosen lane drawn from the planted conditional logit."""
    rng = np.random.default_rng(seed)
    beta = {"shadowed": beta_shadow, "log_lane_m": -0.8, "forward_m": 0.03,
            "receiver_pressure_m": 0.15, "receiver_detected": 0.4}  # fmt: skip
    rows = []
    for g in range(n_sets):
        k = int(rng.integers(4, 11))
        lane = rng.uniform(5, 50, k)
        x = {
            "shadowed": (rng.random(k) < 0.3).astype(float),
            "log_lane_m": np.log(lane),
            "forward_m": rng.uniform(-20, 30, k),
            "receiver_pressure_m": rng.uniform(0.5, 12, k),
            "receiver_detected": (rng.random(k) < 0.7).astype(float),
        }
        u = sum(beta[n] * x[n] for n in beta)
        p = np.exp(u - u.max())
        pick = rng.choice(k, p=p / p.sum())
        for j in range(k):
            rows.append(
                {"match_id": g % n_matches, "instant_id": g, "receiver_id": j,
                 "lane_m": lane[j], "forward_m": x["forward_m"][j],
                 "receiver_pressure_m": x["receiver_pressure_m"][j],
                 "receiver_detected": bool(x["receiver_detected"][j]),
                 "closed_dot": bool(x["shadowed"][j]), "chosen": j == pick, "ends_in_pass": True}
            )  # fmt: skip
    return pl.DataFrame(rows)


def test_one_chosen_per_choice_set():
    table, counts = choice.choice_table(synthetic_sets(50, -1.0), "closed_dot")
    per = table.group_by(choice.GROUP).agg(pl.col("chosen").sum())
    assert (per["chosen"] == 1).all()
    assert counts["sets"] == counts["sets_kept"] == 50
    bad = synthetic_sets(3, 0.0).with_columns(pl.lit(True).alias("chosen"))
    with pytest.raises(ValueError, match="more than one"):
        choice.choice_table(bad, "closed_dot")


def test_target_outside_set_dropped_and_counted():
    lanes = synthetic_sets(20, 0.0)
    # set 0: the target is missing (outside the length bounds); set 1: possession not a pass
    lanes = lanes.filter(~((pl.col("instant_id") == 0) & pl.col("chosen")))
    lanes = lanes.with_columns(
        pl.when(pl.col("instant_id") == 1).then(None).otherwise(pl.col("chosen")).alias("chosen"),
        (pl.col("instant_id") != 1).alias("ends_in_pass"),
    )
    table, counts = choice.choice_table(lanes, "closed_dot")
    assert counts["sets"] == 19 and counts["sets_target_outside"] == 1
    assert counts["sets_kept"] == 18
    assert not table.filter(pl.col("instant_id").is_in([0, 1])).height


def test_conditional_logit_recovers_planted_beta():
    table, _ = choice.choice_table(synthetic_sets(4000, -1.0, seed=1), "closed_dot")
    fit = choice.fit_choice(table, COVS)
    assert fit["converged"] == 1.0
    assert fit["beta_shadowed"] == pytest.approx(-1.0, abs=3 * fit["se_shadowed"])
    assert fit["beta_log_lane_m"] == pytest.approx(-0.8, abs=3 * fit["se_log_lane_m"])
    assert fit["beta_receiver_pressure_m"] == pytest.approx(0.15, abs=0.05)


def test_matches_statsmodels_conditional_logit():
    from statsmodels.discrete.conditional_models import ConditionalLogit

    table, _ = choice.choice_table(synthetic_sets(300, -0.7, seed=2), "closed_dot")
    ours = choice.fit_choice(table, COVS)
    X, _ = choice._design(table, COVS)
    ref = ConditionalLogit(
        table["chosen"].cast(pl.Float64).to_numpy(), X, groups=choice._group_codes(table)
    ).fit(disp=False)
    # statsmodels stops its quasi-Newton search ~1e-4 short of the optimum; Newton converges to it
    assert np.allclose(
        [ours[f"beta_{n}"] for n in ["shadowed", *COVS]], np.asarray(ref.params), atol=1e-3
    )
    beta = np.asarray([ours[f"beta_{n}"] for n in ["shadowed", *COVS]])
    assert ref.model.loglike(beta) >= ref.model.loglike(np.asarray(ref.params)) - 1e-9
    assert ours["loglik"] == pytest.approx(ref.model.loglike(beta), abs=1e-6)  # same likelihood
    assert np.allclose(
        [ours[f"se_{n}"] for n in ["shadowed", *COVS]], np.asarray(ref.bse), rtol=1e-3
    )


def test_match_cluster_bootstrap_resamples_matches(monkeypatch):
    table, _ = choice.choice_table(synthetic_sets(600, -1.0, seed=3, n_matches=6), "closed_dot")
    seen = []
    real = choice.clogit

    def spy(X, y, groups):
        seen.append(groups)
        return real(X, y, groups)

    monkeypatch.setattr(choice, "clogit", spy)
    out = choice.bootstrap_choice(table, COVS, "match_id", reps=30, seed=0)
    assert out["failures"] == 0 and out["reps"] == 30
    assert out["lo_shadowed"] < -1.0 < out["hi_shadowed"]
    # every replicate holds six matches' worth of sets (100 each): a match drawn twice enters as
    # two copies with distinct set ids, rather than merging its sets into one
    assert all(np.unique(g).size == 600 for g in seen)
    copies = [np.unique(g // 600) for g in seen]  # the copy index j of each set id
    assert all(c.tolist() == list(range(6)) for c in copies)


def test_raw_rates_by_flag():
    table, _ = choice.choice_table(synthetic_sets(500, -2.0, seed=4), "closed_dot")
    rates = choice.raw_rates(table)
    assert rates["shadowed"].to_list() == [0.0, 1.0]
    assert rates["chosen_rate"][1] < rates["chosen_rate"][0]


def test_ratio_bootstrap_stratified_by_match():
    rng = np.random.default_rng(0)
    n = 2000
    frame = pl.DataFrame(
        {"match_id": rng.integers(0, 2, n), "possession_id": rng.integers(0, 150, n),
         "num": rng.poisson(2.0, n), "den": rng.poisson(1.0, n) + 1}
    )  # fmt: skip
    point, lo, hi = scoring.cluster_bootstrap_ratio(
        frame, "num", "den", "possession_id", "match_id", reps=300, seed=1
    )
    assert point == pytest.approx(frame["num"].sum() / frame["den"].sum())
    assert lo < point < hi and hi - lo < 0.3
    same = scoring.cluster_bootstrap_ratio(frame, "den", "den", "possession_id", None, 50, 1)
    assert same == pytest.approx((1.0, 1.0, 1.0))
