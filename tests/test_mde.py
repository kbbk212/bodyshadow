"""The synthetic pass generator and the minimum-detectable-effect simulation (phase 4b / 8a).

The MDE is what turns a null result into evidence rather than an absence of it, so the simulation
has to behave like a power calculation: more data must make the detectable effect smaller.
"""

import numpy as np
import pytest

from bodyshadow.metrics import scoring
from bodyshadow.synth.passes import generate_passes_only


@pytest.fixture
def cfg(make_cfg):
    return make_cfg({})


def test_generator_matches_the_requested_base_rate(cfg):
    rng = np.random.default_rng(0)
    rep = generate_passes_only(20_000, 0.83, 2_000, 0.4, rng)
    assert rep.table["completed"].mean() == pytest.approx(0.83, abs=0.02)


def test_generator_is_deterministic_from_the_rng(cfg):
    a = generate_passes_only(200, 0.8, 50, 0.3, np.random.default_rng(3)).table
    b = generate_passes_only(200, 0.8, 50, 0.3, np.random.default_rng(3)).table
    assert a.equals(b)


def test_generator_plants_the_effect_it_says_it_does():
    """With beta1 > 0, wide gaps complete more often; with beta1 = 0 the body is irrelevant."""
    planted = generate_passes_only(20_000, 0.8, 2_000, 1.5, np.random.default_rng(1)).table
    null = generate_passes_only(20_000, 0.8, 2_000, 0.0, np.random.default_rng(1)).table
    for table, expect_effect in ((planted, True), (null, False)):
        width = table["width_union_1"].fill_null(0.65).to_numpy()
        wide = table["completed"].to_numpy()[width > np.median(width)].mean()
        narrow = table["completed"].to_numpy()[width <= np.median(width)].mean()
        assert bool(narrow - wide > 0.01) is expect_effect


def test_generator_columns_cover_both_feature_sets(cfg):
    from bodyshadow.shadow import models

    table = generate_passes_only(50, 0.8, 20, 0.2, np.random.default_rng(0)).table
    prepared = models.prepare_table(table, cfg, 0.5)
    for feature in set(models.base_features(cfg)) | set(models.body_features(cfg)):
        assert feature in prepared.columns


def test_padded_slots_have_no_body():
    table = generate_passes_only(500, 0.8, 100, 0.2, np.random.default_rng(2)).table
    padded = table.filter("padded_3")
    assert padded.height > 0
    assert padded["width_union_3"].is_null().all()
    assert not padded["body_usable_3"].any()


@pytest.mark.slow
def test_mde_decreases_with_n(cfg):
    """Twice the passes must not need a bigger planted effect to be detected."""
    betas = [0.4, 0.8, 1.6]
    possessions = np.repeat(np.arange(120), 3)
    small = scoring.minimum_detectable_effect(
        360, 0.83, possessions, betas, reps=12, cfg=cfg, bootstrap_reps=150
    )
    large = scoring.minimum_detectable_effect(
        720, 0.83, np.repeat(np.arange(240), 3), betas, reps=12, cfg=cfg, bootstrap_reps=150
    )
    assert np.nan_to_num(large["mde"], nan=np.inf) <= np.nan_to_num(small["mde"], nan=np.inf)
    assert all(large["power"][b] >= small["power"][b] - 0.2 for b in betas)


@pytest.mark.slow
def test_mde_has_no_power_against_a_zero_effect(cfg):
    """A planted effect of 0 must be "detected" at roughly the false-positive rate, not often."""
    out = scoring.minimum_detectable_effect(
        600, 0.83, np.repeat(np.arange(200), 3), [0.0], reps=20, cfg=cfg, bootstrap_reps=150
    )
    assert out["power"][0.0] <= 0.2
    assert np.isnan(out["mde"])
