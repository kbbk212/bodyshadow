"""Phase 8: the kit's contract, checks, ladder and report."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bodyshadow.config import load_config
from bodyshadow.kit import KitInputError, check, checks, ladder
from bodyshadow.synth.units import generate_units

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO / "configs" / "paths.demo.yaml")


def result(enough=True, b=True, power=0.9, placebo=None, c=True, c4=None):
    return {
        "c0": {"enough": enough},
        "c1": {"b": {"passes": b, "r_full": 0.5}, "c": {"passes": c}},
        "c2": {0.5: power},
        "c3": placebo or {},
        "c4": c4,
    }


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"enough": False}, "insufficient_data"),
        ({"b": False, "power": 0.2}, "not_shown_underpowered"),
        ({"b": False}, "not_stable"),
        ({"placebo": {"p": {"passes": True, "r_full": 0.6}}}, "follows_situation"),
        ({"placebo": {"p": {"passes": True, "r_full": 0.4}}}, "stable_no_link"),
        ({"c": False}, "team_not_player"),
        ({}, "stable_no_link"),
        ({"c4": {"positive": False}}, "stable_no_link"),
        ({"c4": {"positive": True}}, "performance_candidate"),
    ],
)
def test_ladder(kwargs, expected):
    assert ladder.verdict(result(**kwargs), 0.5, 0.5) == expected
    assert expected in ladder.VERDICTS


def units_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": [1, 1, 2],
            "player_id": [10, 11, 10],
            "team_id": [5, 5, 5],
            "position_group": ["CB", "FB", "CB"],
            "match_order": [0, 0, 1],
            "value": [0.1, 0.2, 0.3],
            "weight": [40.0, 50.0, 60.0],
        }
    )


def test_missing_column_is_named():
    with pytest.raises(KitInputError, match="weight"):
        checks.validate_units(units_table().drop("weight"))


def test_duplicate_player_match_is_rejected():
    u = units_table()
    with pytest.raises(KitInputError, match="more than one row"):
        checks.validate_units(pl.concat([u, u.head(1)]))


def test_non_positive_weight_is_rejected():
    with pytest.raises(KitInputError, match="positive"):
        checks.validate_units(units_table().with_columns(pl.lit(0.0).alias("weight")))


def test_missing_placebo_column_is_named():
    with pytest.raises(KitInputError, match="placebo"):
        checks.validate_units(units_table(), placebo=["nope"])


def test_variants_remove_position_and_team():
    d = checks.variants(checks.validate_units(units_table()))
    cb = d.filter(pl.col("position_group") == "CB")
    assert (cb["b"] * cb["weight"]).sum() == pytest.approx(0.0, abs=1e-12)
    assert d.filter(pl.col("position_group") == "FB")["b"].to_list() == [pytest.approx(0.0)]


def test_bound_warning_for_a_capped_metric(cfg):
    u, _ = generate_units(cfg, 0.0, seed=3)
    capped = u.with_columns(
        pl.when(pl.col("value") > -0.05).then(1.5).otherwise(pl.col("value")).alias("value")
    )
    assert checks.exposure(checks.validate_units(capped), cfg)["bound_warning"]
    assert not checks.exposure(checks.validate_units(u), cfg)["bound_warning"]


def test_a_rich_planted_skill_with_an_outcome_is_a_candidate(cfg):
    u, o = generate_units(cfg, 1.0, matches_per_player=10, link=0.8, seed=4)
    r = check(u, cfg, outcome=o)
    assert r.verdict == "performance_candidate"
    assert r.c1["b"]["r_full"] > 0.5


def test_without_an_outcome_a_stable_metric_stops_at_no_link(cfg):
    u, _ = generate_units(cfg, 1.0, matches_per_player=10, seed=5)
    assert check(u, cfg).verdict == "stable_no_link"


def test_a_placebo_equal_to_the_value_follows_the_situation(cfg):
    u, _ = generate_units(cfg, 1.0, matches_per_player=10, seed=6)
    r = check(u.with_columns(pl.col("value").alias("copy")), cfg, placebo=["copy"])
    assert r.verdict == "follows_situation"


@pytest.mark.slow
def test_no_skill_rarely_passes(cfg):
    hits = 0
    for s in range(50):
        u, _ = generate_units(cfg, 0.0, seed=1000 + s)
        hits += checks.stability(checks.variants(checks.validate_units(u)), "b", cfg, reps=300)[
            "passes"
        ]
    assert hits / 50 <= 0.12


def test_report_and_figure(cfg, tmp_path):
    u, o = generate_units(cfg, 0.5, matches_per_player=6, link=0.5, placebo=True, seed=7)
    r = check(u, cfg, outcome=o, placebo=["placebo"], name="demo")
    md = r.to_markdown()
    assert "# Kit report: demo" in md and r.verdict in md and "C3: placebo" in md
    path = r.figure(tmp_path / "f.png")
    assert path.stat().st_size > 5_000
    d = r.to_dict()
    assert "halves" not in d["c1"]["b"] and np.isfinite(d["c1"]["b"]["r_full"])
