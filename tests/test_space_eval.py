"""Phase 7i evaluation: the danger gate, the shuffled control, the ladder."""

import numpy as np
import polars as pl
import pytest

from scripts.space_eval import shuffled_exposure, v1_fit, verdict


def frames(n=6000, effect=1.0, seed=0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    bd = rng.uniform(0, 0.3, n)
    e = rng.normal(0, 1, n)
    p = 1 / (1 + np.exp(-(-2.5 + 3 * bd + effect * e)))
    return pl.DataFrame(
        {"match_id": rng.integers(1, 5, n).astype(np.int32), "possession_id": rng.integers(0, 600, n).astype(np.int32),
         "exposure": e, "ball_danger": bd, "shot_10s": rng.random(n) < p}
    )  # fmt: skip


def test_v1_finds_a_real_link_and_the_shuffle_breaks_it(tmp_cfg):
    f = frames()
    assert v1_fit(f, "exposure", tmp_cfg, 60)["lo"] > 0
    s = f.with_columns(pl.Series("e2", shuffled_exposure(f, 5, 1)))
    r = v1_fit(s, "e2", tmp_cfg, 60)
    assert r["lo"] <= 0 <= r["hi"]


def test_shuffle_keeps_match_and_changes_possession():
    f = pl.DataFrame(
        {
            "match_id": [1, 1, 2, 2],
            "possession_id": [1, 2, 1, 2],
            "exposure": [10.0, 20.0, 30.0, 40.0],
            "ball_danger": [0.1, 0.1, 0.1, 0.1],
        }
    )
    assert shuffled_exposure(f, 1, 0).tolist() == [20.0, 10.0, 40.0, 30.0]


def res(coef=1.0, lo=0.5, share=0.9, neg=(-0.1, 0.1), b=True, c=True, t2=True, power=0.9) -> dict:
    return {
        "v1": {"coef": coef, "lo": lo, "lomo_share": share},
        "negative_control": {"lo": neg[0], "hi": neg[1]},
        "t1": {"b": {"passes": b}, "c": {"passes": c}},
        "t2": {"positive": t2},
        "power": {0.5: power},
    }


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({}, "individual performance candidate"),
        ({"t2": False}, "stable value, unproven link"),
        ({"c": False}, "team-or-player"),
        ({"b": False}, "team-level measure"),
        ({"b": False, "power": 0.2}, "underpowered"),
        ({"neg": (0.2, 0.5)}, "danger gate failed"),
        ({"lo": -0.1}, "danger gate failed"),
        ({"share": 0.5}, "danger gate failed"),
    ],
)
def test_ladder(tmp_cfg, kw, expected):
    assert verdict(res(**kw), tmp_cfg)["verdict"] == expected
