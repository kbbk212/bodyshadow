"""Phase 8a: synthetic player-by-match tables."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bodyshadow.config import load_config
from bodyshadow.kit import checks
from bodyshadow.synth.units import _round_robin, _schedule, generate_units

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO / "configs" / "paths.demo.yaml")


def test_deterministic(cfg):
    a, oa = generate_units(cfg, 0.25, seed=9)
    b, ob = generate_units(cfg, 0.25, seed=9)
    assert a.equals(b) and oa.equals(ob)


def test_meets_the_kit_contract(cfg):
    u, o = generate_units(cfg, 0.25, link=0.5, placebo=True, seed=1)
    checks.validate_units(u, placebo=["placebo"])
    checks.validate_outcome(o)


def test_structure_like_the_real_data(cfg):
    u, _ = generate_units(cfg, 0.25, seed=2)
    per_player = u.group_by("player_id").len()["len"]
    assert per_player.median() == 2
    assert 5 <= per_player.max() <= 8
    assert u.select(pl.struct("match_id", "team_id").n_unique()).item() == sum(
        cfg.synth.units["team_matches"]
    )


@pytest.mark.parametrize("k", [2, 10, 38])
def test_round_robin_gives_every_team_k_matches(k):
    counts = np.bincount(np.array(_round_robin(13, k)).ravel(), minlength=13)
    assert (counts == k).all()


def test_schedule_matches_the_counts():
    target = [7, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1]
    counts = np.bincount(
        np.array(_schedule(target, np.random.default_rng(0))).ravel(), minlength=13
    )
    assert counts.tolist() == target


def test_rich_players_play_every_match(cfg):
    u, _ = generate_units(cfg, 0.25, matches_per_player=10, seed=3)
    assert set(u.group_by("player_id").len()["len"].to_list()) == {10}


def test_no_skill_means_no_player_variance(cfg):
    u, _ = generate_units(cfg, 0.0, matches_per_player=38, seed=4)
    d = checks.variants(checks.validate_units(u))
    pm = d.group_by("player_id").agg(pl.col("b").mean())
    # with no skill, a player's mean over 38 matches is noise of SD about sqrt(1.25 / 38) / sqrt(70)
    assert float(pm["b"].std()) < 0.035


def test_outcome_carries_the_link(cfg):
    u, o = generate_units(cfg, 0.5, matches_per_player=10, link=1.0, seed=5)
    d = u.join(o, on=["match_id", "player_id"])
    skill = d.group_by("player_id").agg(pl.col("value").mean(), pl.col("outcome").mean())
    assert np.corrcoef(skill["value"], skill["outcome"])[0, 1] > 0.3
