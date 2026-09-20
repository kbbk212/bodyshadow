"""The two feature sets, the baseline's tuned constant, and the pipeline's ability to tell a
planted body effect from no effect at all (phase 4b).

`test_body_model_recovers_planted_effect` and `test_body_model_invents_nothing` are the pair that
makes a null on real data credible: the same code finds an effect that is there and does not find
one that is not.
"""

import numpy as np
import polars as pl
import pytest

from bodyshadow.metrics import scoring
from bodyshadow.shadow import evaluate, models
from bodyshadow.synth.passes import generate_passes_only


@pytest.fixture
def cfg(make_cfg):
    return make_cfg({})


def synth(cfg, n=600, beta1=0.0, seed=0, n_possessions=200):
    rng = np.random.default_rng(seed)
    return generate_passes_only(
        n, 0.83, n_possessions, beta1, rng, k=int(cfg.passblock.defenders_per_pass)
    ).table


def test_feature_sets_differ_only_in_body_columns(cfg):
    base, body = set(models.base_features(cfg)), set(models.body_features(cfg))
    k = int(cfg.passblock.defenders_per_pass)
    assert base - body == {f"gap_base_{j + 1}" for j in range(k)}
    assert body - base == {
        f"{n}_{j + 1}" for j in range(k) for n in ("gap_body", "cos_phi", "sin_phi")
    }
    assert len(base) == len(models.base_features(cfg))  # no duplicates


def test_baseline_features_contain_no_body_column(cfg):
    forbidden = ("width", "gap_body", "phi")
    assert not [f for f in models.base_features(cfg) if f.startswith(forbidden)]


def test_prepare_table_gap_base_follows_the_constant(cfg):
    table = synth(cfg, n=50)
    wide = models.prepare_table(table, cfg, 1.0)
    narrow = models.prepare_table(table, cfg, 0.2)
    assert np.allclose(
        wide["gap_base_1"].to_numpy() + 0.4, narrow["gap_base_1"].to_numpy(), atol=1e-5
    )


def test_padded_slots_cannot_separate_the_models(cfg):
    """A slot with no defender must give both models the same number, or padding itself would
    look like a body effect."""
    prepared = models.prepare_table(synth(cfg, n=400, seed=3), cfg, 0.5)
    padded = prepared.filter(pl.col("padded_1"))
    assert padded.height > 0
    assert np.allclose(padded["gap_body_1"].to_numpy(), padded["gap_base_1"].to_numpy())
    assert (padded["cos_phi_1"] == 0.0).all() and (padded["sin_phi_1"] == 0.0).all()


def test_design_matrix_reports_missing_columns(cfg):
    with pytest.raises(KeyError, match="nonexistent"):
        models.design_matrix(synth(cfg, n=10), ["nonexistent"])


def test_tune_fixed_width_picks_from_the_grid(cfg):
    grid = [float(w) for w in cfg.passblock.fixed_width_grid]
    width = models.tune_fixed_width(synth(cfg, n=250, seed=1), grid, cfg)
    assert width in grid


@pytest.mark.parametrize("kind", ["logistic", "xgboost"])
def test_models_predict_probabilities(cfg, kind):
    prepared = models.prepare_table(synth(cfg, n=300, seed=2), cfg, 0.5)
    p = models.fit_predict(prepared[:200], prepared[200:], models.body_features(cfg), kind, cfg)
    assert p.shape == (100,)
    assert np.all((p > 0.0) & (p < 1.0))


def test_out_of_fold_predicts_every_row_once(cfg):
    table = synth(cfg, n=300, seed=4)
    oof = evaluate.out_of_fold(table, cfg, scheme="possession", tune_width=False)
    assert oof.height == table.height
    assert oof["p_base"].is_finite().all() and oof["p_body"].is_finite().all()
    assert set(oof["fold"].unique().to_list()) == set(range(int(cfg.passblock.cv.n_splits)))


def test_transfer_scheme_has_one_fold_per_match(cfg):
    table = synth(cfg, n=300, seed=5)
    oof = evaluate.out_of_fold(table, cfg, scheme="match", tune_width=False)
    per_fold = evaluate.per_fold_delta(oof)
    assert per_fold.height == table["match_id"].n_unique()


def _delta(cfg, table, reps=300):
    oof = evaluate.out_of_fold(table, cfg, scheme="possession")
    return scoring.cluster_bootstrap_delta(
        oof, scoring.log_loss, "possession_id", "match_id", reps=reps, seed=1
    )


@pytest.mark.slow
def test_body_model_recovers_planted_effect(cfg):
    """Completion depends on `gap_body`: the body-aware model must win, CI clear of 0.

    The planted effect is deliberately huge (beta1 = 8 logits per metre of lane gap, about 35
    percentage points between a p10- and a p90-wide defender). That is not a plausible football
    effect; it is the size this design can see, which is what the MDE simulation goes on to
    quantify. The point of the test is only that the pipeline *can* find an effect that is there.
    """
    point, lo, hi = _delta(cfg, synth(cfg, n=1500, beta1=8.0, seed=11, n_possessions=400))
    assert point < 0.0
    assert hi < 0.0


@pytest.mark.slow
def test_body_model_invents_nothing(cfg):
    """Completion depends on distance and length only: the CI must straddle 0."""
    point, lo, hi = _delta(cfg, synth(cfg, n=1500, beta1=0.0, seed=12, n_possessions=400))
    assert lo <= 0.0 <= hi


def test_placebo_table_keeps_the_width_marginal(cfg):
    table = synth(cfg, n=400, seed=7)
    shuffled = evaluate.placebo_table(table, cfg, seed=0)
    before = table["width_union_1"].drop_nulls().sort().to_numpy()
    after = shuffled["width_union_1"].drop_nulls().sort().to_numpy()
    assert np.allclose(before, after, equal_nan=True)
    assert shuffled.height == table.height
    assert not np.allclose(
        table["width_union_1"].fill_null(0).to_numpy(),
        shuffled["width_union_1"].fill_null(0).to_numpy(),
    )


def test_possession_ids_colliding_across_matches_are_refused(cfg):
    """SkillCorner numbers possessions per match; the raw column would leak across the two."""
    table = synth(cfg, n=200, seed=8).with_columns(
        (pl.int_range(pl.len(), dtype=pl.Int32) % 50).alias("possession_id")
    )
    with pytest.raises(ValueError, match="more than one match"):
        evaluate.make_folds(table, cfg, "possession")
    fixed = evaluate.with_unique_possessions(table, cfg)
    evaluate.make_folds(fixed, cfg, "possession")
    assert fixed.group_by("possession_id").agg(pl.col("match_id").n_unique())["match_id"].max() == 1
