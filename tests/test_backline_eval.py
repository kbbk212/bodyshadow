"""Phase 7m: the ladders, the logistic fit, and the within-line share."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts import backline_eval as ev

CFG = SimpleNamespace(
    backline=SimpleNamespace(
        power={"gate_shift_sd": 0.5, "gate": 0.5}, min_team_moments=2, min_exposure=2
    )
)


def result(g1=True, b=True, t2=False, team_power=0.9, ind=False, ind_power=0.9, ctrl=False, ctrl_r=0.1, ind_r=0.5, real=(False, False, False), control=(False, False, False)):  # fmt: skip
    return {
        "g1": {"passes": g1},
        "power_team": {0.5: team_power},
        "power_individual": {0.5: ind_power},
        "t1": {"b": {"passes": b}},
        "t2": {"positive": t2},
        "t3": {c: {"above_one": r} for c, r in zip(ev.COACHED, real, strict=True)},
        "t3_control": {f"att_{c}": {"above_one": r} for c, r in zip(ev.COACHED, control, strict=True)},
        "t4": {"b": {"passes": ind, "r_full": ind_r}},
        "t4_control": {"b": {"passes": ctrl, "r_full": ctrl_r}},
    }  # fmt: skip


@pytest.mark.parametrize(
    ("kwargs", "team"),
    [
        ({"g1": False, "t2": True}, "detector_invalid"),
        ({"b": False}, "team_not_stable"),
        ({"b": False, "team_power": 0.2}, "team_not_stable_underpowered"),
        ({}, "team_stable_no_link"),
        ({"t2": True}, "team_metric_candidate"),
    ],
)
def test_team_ladder(kwargs, team):
    assert ev.verdicts(result(**kwargs), CFG)["team"] == team


@pytest.mark.parametrize(
    ("kwargs", "individual"),
    [
        ({}, "individual_not_stable"),
        ({"ind_power": 0.2}, "individual_not_stable_underpowered"),
        ({"ind": True, "ctrl": True, "ctrl_r": 0.6}, "role_artefact"),
        ({"ind": True, "ctrl": True, "ctrl_r": 0.4}, "individual_candidate"),
        ({"ind": True}, "individual_candidate"),
    ],
)
def test_individual_ladder(kwargs, individual):
    assert ev.verdicts(result(**kwargs), CFG)["individual"] == individual


def test_shape_ladder():
    v = ev.verdicts(result(real=(True, True, False), control=(True, False, False)), CFG)["shape"]
    assert v == {"stagger_m": "not_specific", "max_gap_m": "supported", "to_mid_m": "not_supported"}


def test_irls_matches_a_known_logistic():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 40_000)
    y = (rng.random(x.size) < 1 / (1 + np.exp(-(-1.0 + 0.7 * x)))).astype(float)
    b = ev.irls(np.column_stack([np.ones(x.size), x]), y)
    assert b == pytest.approx([-1.0, 0.7], abs=0.04)


def test_irls_weights_equal_duplicates():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(400), rng.normal(0, 1, 400)])
    y = (rng.random(400) < 0.4).astype(float)
    w = rng.integers(0, 3, 400).astype(float)
    i = np.repeat(np.arange(400), w.astype(int))
    assert ev.irls(X, y, w) == pytest.approx(ev.irls(X[i], y[i]), abs=1e-4)


def test_within_line_cancels_the_team_total():
    d = pl.DataFrame(
        {"match_id": [1] * 4, "team_id": [9] * 4, "nearest_id": [1, 1, 2, 2], "x": range(4)}
    )
    brk = pl.DataFrame({"match_id": [1] * 2, "team_id": [9] * 2, "responsible_id": [1, 1]})
    roster = pl.DataFrame({"match_id": [1, 1], "player_id": [1, 2], "position_group": ["CB", "CB"]})
    pm = ev.within_line(d, brk, "nearest_id", "responsible_id", roster, CFG).sort("player_id")
    assert pm["a"].to_list() == pytest.approx([50.0, -50.0])
    assert pm["b"].to_list() == pytest.approx([50.0, -50.0])
