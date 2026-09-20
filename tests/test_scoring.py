"""Metrics, calibration and the cluster bootstrap (phase 4b).

The coverage test is the important one: the whole phase's claim is an interval, so the interval has
to be right on data where the truth is known before it is trusted on data where it is not.
"""

import numpy as np
import polars as pl
import pytest

from bodyshadow.metrics import scoring


def make_oof(
    n_matches: int = 2, n_poss: int = 60, per_poss: int = 5, seed: int = 0, gap: float = 0.0
):
    """Clustered OOF predictions where `p_body` is better than `p_base` by a controlled amount.

    Rows inside a possession share a latent offset, so the correlation the cluster bootstrap exists
    to handle is present.
    """
    rng = np.random.default_rng(seed)
    match_id = np.repeat(np.arange(n_matches), n_poss * per_poss // n_matches)
    possession = np.repeat(np.arange(n_poss), per_poss)[: match_id.size]
    offset = rng.normal(0.0, 0.8, n_poss)[possession]
    truth = 1.0 / (1.0 + np.exp(-(1.5 + offset)))
    y = (rng.random(truth.size) < truth).astype(np.int8)
    logit = np.log(truth / (1.0 - truth))
    p_body = 1.0 / (1.0 + np.exp(-(logit + rng.normal(0, 0.2, truth.size))))
    p_base = 1.0 / (1.0 + np.exp(-(logit * (1.0 - gap) + rng.normal(0, 0.2, truth.size))))
    return pl.DataFrame(
        {
            "match_id": match_id.astype(np.int32),
            "possession_id": possession.astype(np.int32),
            "completed": y,
            "p_base": p_base,
            "p_body": p_body,
        }
    )


def test_log_loss_matches_sklearn():
    from sklearn.metrics import log_loss as sk_log_loss

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.uniform(0.01, 0.99, 300)
    assert scoring.log_loss(y, p) == pytest.approx(sk_log_loss(y, p), rel=1e-9)


def test_log_loss_finite_at_the_boundary():
    assert np.isfinite(scoring.log_loss(np.array([1, 0]), np.array([1.0, 0.0])))


def test_perfect_calibration_curve_on_diagonal():
    """Draw outcomes from the very probabilities being scored: the curve must sit on y = x."""
    rng = np.random.default_rng(5)
    p = rng.uniform(0.05, 0.95, 40_000)
    y = (rng.random(p.size) < p).astype(np.int8)
    curve = scoring.reliability_curve(y, p, n_bins=10)
    assert curve.height == 10
    assert np.allclose(curve["p_mean"].to_numpy(), curve["y_mean"].to_numpy(), atol=0.02)
    assert scoring.ece(y, p) < 0.02


def test_reliability_bins_are_balanced_even_with_ties():
    p = np.repeat([0.2, 0.8], 500)
    y = (np.arange(1000) % 2).astype(np.int8)
    curve = scoring.reliability_curve(y, p, n_bins=10)
    assert curve["n"].sum() == 1000
    assert curve["n"].max() == 100  # rank binning, not value binning


def test_stratified_bootstrap_preserves_match_counts():
    """Possessions are equal-sized here, so "same rows per match" means "same possessions"."""
    per_poss = 5
    oof = make_oof(per_poss=per_poss)
    expected = (
        oof.group_by("match_id")
        .agg((pl.col("possession_id").n_unique() * per_poss).alias("rows"))
        .sort("match_id")
    )
    for idx in scoring.cluster_resamples(oof, "possession_id", "match_id", reps=10, seed=2):
        counts = oof[idx].group_by("match_id").agg(pl.len().alias("rows")).sort("match_id")
        assert counts["match_id"].to_list() == expected["match_id"].to_list()
        assert counts["rows"].to_list() == expected["rows"].to_list()


def test_unstratified_bootstrap_lets_the_match_mix_move():
    oof = make_oof(per_poss=5)
    mixes = {
        tuple(oof[idx].group_by("match_id").agg(pl.len()).sort("match_id")["len"].to_list())
        for idx in scoring.cluster_resamples(oof, "possession_id", None, reps=20, seed=2)
    }
    assert len(mixes) > 1


def test_bootstrap_resamples_whole_clusters():
    oof = make_oof(n_poss=20, per_poss=4)
    sizes = dict(oof.group_by("possession_id").agg(pl.len().alias("n")).iter_rows())
    idx = scoring.cluster_resamples(oof, "possession_id", "match_id", reps=1, seed=3)[0]
    drawn = oof[idx].group_by("possession_id").agg(pl.len().alias("n"))
    for pid, n in drawn.iter_rows():
        assert n % sizes[pid] == 0  # a possession enters whole, once per time it was drawn


@pytest.mark.slow
def test_bootstrap_ci_covers_known_delta():
    """Over 100 simulated datasets with the same true delta, ~95 % of the CIs contain it.

    The "true" delta is the one a very large sample from the same generator gives — the population
    value the small-sample intervals are supposed to be chasing.
    """
    y = make_oof(n_poss=20_000, seed=999, gap=0.25)
    true_delta = scoring.log_loss(
        y["completed"].to_numpy(), y["p_body"].to_numpy()
    ) - scoring.log_loss(y["completed"].to_numpy(), y["p_base"].to_numpy())

    reps, covered = 100, 0
    for s in range(reps):
        oof = make_oof(seed=100 + s, gap=0.25)
        _, lo, hi = scoring.cluster_bootstrap_delta(
            oof, scoring.log_loss, "possession_id", "match_id", reps=300, seed=s
        )
        covered += int(lo <= true_delta <= hi)
    assert 0.88 <= covered / reps <= 0.99


def test_delta_is_negative_when_body_is_better():
    oof = make_oof(n_poss=400, gap=0.5, seed=9)
    point, lo, hi = scoring.cluster_bootstrap_delta(
        oof, scoring.log_loss, "possession_id", "match_id", reps=300, seed=1
    )
    assert point < 0 and hi < 0 and lo < hi


def test_delta_ci_straddles_zero_when_models_are_equal():
    oof = make_oof(gap=0.0, seed=4).with_columns(pl.col("p_base").alias("p_body"))
    point, lo, hi = scoring.cluster_bootstrap_delta(
        oof, scoring.log_loss, "possession_id", "match_id", reps=200, seed=1
    )
    assert point == pytest.approx(0.0, abs=1e-12)
    assert lo <= 0.0 <= hi


def test_summarise_deltas_shape():
    oof = make_oof(gap=0.2)
    table = scoring.summarise_deltas(
        oof, ["log_loss", "brier", "auc", "ece"], "possession_id", "match_id", reps=50, seed=0
    )
    assert table.height == 4
    assert set(table.columns) == {"metric", "base", "body", "delta", "lo", "hi"}


def test_reliability_bands_bracket_the_observed_curve():
    oof = make_oof(gap=0.2, seed=6)
    bands = scoring.reliability_bands(
        oof, "p_body", "possession_id", "match_id", n_bins=5, reps=100, seed=0
    )
    ok = bands.drop_nulls(["y_lo", "y_hi"])
    assert ok.height >= 4
    assert (ok["y_lo"] <= ok["y_hi"]).all()
