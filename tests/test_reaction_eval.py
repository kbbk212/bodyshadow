"""Phase 7g: the ladder, the placebo gate, medians, and the leave-one-match-out link."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts import reaction_eval as ev

CFG = SimpleNamespace(reaction=SimpleNamespace(power={"gate_shift_sd": 0.5, "gate": 0.5}))


def result(g1=True, b=True, c=True, pre=False, b_r=0.5, pre_r=0.1, t2=False, power=0.9, g0=True):
    return {
        "power": {0.5: power},
        "g1": {"passes": g1},
        "g0": {"passes": g0},
        "t1": {"b": {"passes": b, "r_full": b_r}, "c": {"passes": c, "r_full": b_r}},
        "t1_placebo": {"b": {"passes": pre, "r_full": pre_r}},
        "t2": {"positive": t2},
    }


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"g1": False, "t2": True}, "no_reaction_signal"),
        ({"b": False}, "not_stable"),
        ({"b": False, "power": 0.3}, "not_stable_underpowered"),
        ({"pre": True, "pre_r": 0.6}, "movement_habit"),
        ({"pre": True, "pre_r": 0.5}, "movement_habit"),
        ({"pre": True, "pre_r": 0.4, "c": False}, "team_or_player"),
        ({"c": False, "t2": True}, "team_or_player"),
        ({}, "stable_no_payoff"),
        ({"pre": True, "pre_r": 0.4}, "stable_no_payoff"),
        ({"t2": True}, "anticipation_candidate"),
    ],
)
def test_ladder(kwargs, expected):
    assert ev.verdict(result(**kwargs), CFG)["verdict"] == expected


def test_g0_never_changes_the_verdict():
    assert (
        ev.verdict(result(g0=False), CFG)["verdict"] == ev.verdict(result(g0=True), CFG)["verdict"]
    )


def moments(match, player, latencies, team=1, group="wide"):
    n = len(latencies)
    return pl.DataFrame(
        {
            "match_id": [match] * n, "player_id": [player] * n, "team_id": [team] * n, "position_group": [group] * n,
            "latency_s": latencies,
        },
        schema_overrides={"match_id": pl.Int32, "player_id": pl.Int32, "team_id": pl.Int32, "latency_s": pl.Float32},
    )  # fmt: skip


def test_player_medians_uses_the_median_and_the_floor():
    rows = pl.concat([moments(1, 7, [0.5, 0.6, 1.5]), moments(1, 8, [1.0])])
    pm = ev.player_medians(rows, "latency_s", 3)
    assert pm["player_id"].to_list() == [7]
    assert pm["a"][0] == pytest.approx(0.6)
    assert pm["team_mean"][0] == pytest.approx(0.8)  # median of all four team moments
    assert pm["b"][0] == pytest.approx(0.0)  # alone in the position group


def test_position_removal_is_weighted_by_moments():
    rows = pl.concat([moments(1, 7, [1.0] * 3), moments(1, 8, [0.0] * 9)])
    pm = ev.player_medians(rows, "latency_s", 3).sort("player_id")
    assert pm["b"].to_list() == pytest.approx([0.75, -0.25])


def test_nulls_do_not_count_as_moments():
    rows = moments(1, 7, [0.5, 0.6, None])
    assert ev.player_medians(rows, "latency_s", 3).is_empty()


def test_other_match_latency_leaves_the_match_out():
    rows = pl.concat([moments(1, 7, [0.2] * 3), moments(2, 7, [0.8] * 3), moments(3, 7, [1.0] * 2)])
    outcome = pl.DataFrame(
        {
            "match_id": [1, 2, 3, 1],
            "player_id": [7, 7, 7, 9],
            "position_group": ["wide"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    d = ev.other_match_latency(rows, "latency_s", outcome, 3).sort("match_id")
    # match 3 has too few moments to contribute but can still be held out; player 9 has no others
    assert d["latency"].to_list() == pytest.approx([0.8, 0.2, 0.5])
    assert d["player_id"].to_list() == [7, 7, 7]


def gate_rows(real_onset, pre_onset, n=2000):
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "match_id": np.repeat([1, 2], n // 2), "possession_id": np.arange(n) // 3, "latency_s": np.full(n, 0.5), "latency_pre_s": np.full(n, 0.5),
            "censored": rng.random(n) > real_onset, "censored_pre": rng.random(n) > pre_onset,
        }
    )  # fmt: skip


def test_g1_passes_only_when_real_beats_placebo():
    assert ev.g1_test(gate_rows(0.7, 0.3), 200, 1)["passes"]
    same = ev.g1_test(gate_rows(0.5, 0.5), 200, 1)
    assert not same["passes"] and same["lo95"] < 0 < same["hi95"]
    assert not ev.g1_test(gate_rows(0.3, 0.7), 200, 1)["passes"]


def test_g1_uses_only_moments_with_a_placebo():
    rows = gate_rows(0.7, 0.3).with_columns(
        pl.when(pl.int_range(pl.len()) % 2 == 0)
        .then(None)
        .otherwise(pl.col("latency_pre_s"))
        .alias("latency_pre_s")
    )
    assert ev.g1_test(rows, 50, 1)["n"] == 1000


def test_within_match_split_finds_a_planted_player_effect():
    cfg = SimpleNamespace(reaction=SimpleNamespace(min_moments=30, bootstrap_reps=100, seed=1))
    rng = np.random.default_rng(3)
    parts = []
    for p, base in enumerate(np.linspace(0.3, 1.2, 12)):
        d = moments(1, p, list(base + rng.normal(0, 0.02, 40)))
        parts.append(d.with_columns(pl.int_range(pl.len()).cast(pl.Int32).alias("frame")))
    res = ev.within_match_split(pl.concat(parts), "latency_s", cfg)
    assert res["r_full"] > 0.95
