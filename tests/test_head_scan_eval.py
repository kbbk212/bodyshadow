"""Phase 7h: the ladder, the halves, and the count simulation."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts import head_scan_eval as ev

CFG = SimpleNamespace(
    scanning=SimpleNamespace(
        power={"gate_sd": 0.25, "gate": 0.5},
        min_units_half=2,
        bootstrap_reps=50,
        seed=1,
    )
)


def result(
    gates=True, b=True, power=0.9, torso=0.1, head=0.5, t2=False, under=False, placebo=False
):
    return {
        "gates_pass": gates,
        "power": {"by_sd": {0.25: power}},
        "t1": {"b": {"passes": b}},
        "t1_torso": {"b": {"r_full": torso}},
        "t1_head_same": {"b": {"r_full": head}},
        "t2": {"positive": t2, "underpowered": under},
        "t2_placebo": {"above_one": placebo},
    }


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"gates": False, "t2": True}, "not_measurable"),
        ({"b": False}, "not_stable"),
        ({"b": False, "power": 0.3}, "not_stable_underpowered"),
        ({"torso": 0.5}, "movement_habit"),
        ({"torso": 0.6, "t2": True}, "movement_habit"),
        ({}, "stable_no_link"),
        ({"under": True}, "stable_no_link_underpowered"),
        ({"t2": True, "placebo": True}, "not_specific"),
        ({"t2": True}, "descriptive_finding"),
    ],
)
def test_ladder(kwargs, expected):
    assert ev.verdict(result(**kwargs), CFG)["verdict"] == expected


def moments(values: list[float], player: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": [1] * len(values),
            "player_id": [player] * len(values),
            "frame": list(range(len(values))),
            "position_group": ["CB"] * len(values),
            "scans": values,
        }
    )


def test_halves_are_odd_and_even_moments_in_time():
    h = ev.halves(moments([1.0, 3.0, 2.0, 5.0]).reverse(), "scans", 2)
    assert h["0"].to_list() == [1.5]  # frames 0 and 2
    assert h["1"].to_list() == [4.0]  # frames 1 and 3


def test_halves_drop_a_player_short_in_one_half():
    assert ev.halves(moments([1.0, 2.0, 3.0]), "scans", 2).is_empty()


def test_halves_ignore_missing_values():
    d = moments([1.0, None, 2.0, 3.0, 4.0, 5.0])
    h = ev.halves(d, "scans", 2)
    assert h["0"].to_list() == [pytest.approx((1 + 3 + 5) / 3)]
    assert h["1"].to_list() == [pytest.approx((2 + 4) / 2)]


def test_rate_factor_one_changes_nothing():
    rng = np.random.default_rng(0)
    y = np.array([0, 1, 2, 3])
    out = ev.thin_or_add(y, np.ones(4), np.array([1.5] * 4), rng)
    assert out.tolist() == y.tolist()


def test_thinning_never_invents_a_scan():
    rng = np.random.default_rng(0)
    y = np.zeros(1000, dtype=np.int64)
    assert ev.thin_or_add(y, np.full(1000, 0.5), np.ones(1000), rng).sum() == 0


def test_rate_factor_scales_the_mean():
    rng = np.random.default_rng(0)
    y = rng.poisson(1.0, 200_000)
    rate = np.ones(y.size)
    assert ev.thin_or_add(y, np.full(y.size, 0.5), rate, rng).mean() == pytest.approx(0.5, abs=0.01)
    assert ev.thin_or_add(y, np.full(y.size, 1.5), rate, rng).mean() == pytest.approx(1.5, abs=0.01)


def test_lower_bound_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    t = rng.normal(0, 1, 200)
    assert ev._lower_bound(t + rng.normal(0, 0.3, 200), t + rng.normal(0, 0.3, 200), 300, rng) > 0.5
    assert ev._lower_bound(rng.normal(0, 1, 200), rng.normal(0, 1, 200), 300, rng) < 0


def test_early_late_split_is_by_time():
    h = ev.halves(moments([1.0, 2.0, 3.0, 4.0]).reverse(), "scans", 2, chrono=True)
    assert h["0"].to_list() == [1.5]
    assert h["1"].to_list() == [3.5]


def test_non_overlapping_windows_share_no_frame():
    d = pl.DataFrame(
        {"match_id": [1] * 5, "player_id": [1] * 5, "frame": [0, 20, 40, 41, 90], "v": range(5)}
    )
    assert ev.non_overlapping(d, 40)["frame"].to_list() == [0, 41, 90]
