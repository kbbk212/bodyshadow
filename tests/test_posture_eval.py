"""Phase 7k: Holm, the verdict labels, and the same-defender comparison."""

import numpy as np
import polars as pl
import pytest

from scripts.posture_eval import boot_p, design, fit, holm, label, ladder


def test_holm_hand_example():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"] == pytest.approx(0.03)
    assert out["c"] == pytest.approx(0.06) and out["b"] == pytest.approx(0.06)


def test_boot_p_two_sided():
    assert boot_p(np.array([1.0, 2.0, 3.0, 4.0])) == 0.0
    assert boot_p(np.array([-1.0, 1.0])) == pytest.approx(1.0)


def q(coef=-1.0, by=(-1.0, -1.0), neg=(-0.5, 0.5), placebo=None, monotone=True) -> dict:
    d = {"primary": {"coef": coef}, "by_match": {"1": by[0], "2": by[1]},
         "negative_control": {"lo": neg[0], "hi": neg[1]}, "dose": {"monotone": monotone}}  # fmt: skip
    if placebo:
        d["placebo"] = {"lo": placebo[0], "hi": placebo[1]}
    return d


GATE = {"passes": True}


@pytest.mark.parametrize(
    ("m", "kw", "padj", "power", "expected"),
    [
        ("p1", {}, 0.01, 0.9, "supported"),
        ("p1", {"neg": (0.1, 0.5)}, 0.01, 0.9, "situation effect"),
        ("p2", {"placebo": (-0.9, -0.1)}, 0.01, 0.9, "situation effect"),
        ("p1", {"monotone": False}, 0.01, 0.9, "situation effect"),
        ("p1", {"coef": 1.0, "by": (1.0, 1.0)}, 0.01, 0.9, "opposite to coaching"),
        (
            "p3",
            {"coef": 1.0, "by": (1.0, 1.0)},
            0.01,
            0.9,
            "supported",
        ),  # no prediction: either way
        ("p1", {"by": (-1.0, 1.0)}, 0.01, 0.2, "underpowered"),  # signs differ between the matches
        ("p1", {}, 0.5, 0.2, "underpowered"),
        ("p1", {}, 0.5, 0.9, "not shown"),
        ("p7", {}, None, 0.9, "replication"),
    ],
)
def test_labels(tmp_cfg, m, kw, padj, power, expected):
    assert label(m, GATE, q(**kw), padj, {1.0: power}, tmp_cfg)["label"] == expected


def test_failed_gate_is_not_measurable(tmp_cfg):
    assert label("p1", {"passes": False}, {}, None, {}, tmp_cfg)["label"] == "not measurable"


def test_ladder_needs_the_bridge():
    labels = {m: {"supported": m == "p2"} for m in ("p1", "p2", "p3", "p4", "p5", "p6")}
    assert "3D-only" in ladder({"labels": labels, "q3": {"p2": {"passes": False}}})["action"]
    assert "7j" in ladder({"labels": labels, "q3": {"p2": {"passes": True}}})["action"]
    none = {m: {"supported": False} for m in labels}
    assert "none" in ladder({"labels": none, "q3": {}})["action"]


def synth(n=1200, within=-2.0, between=4.0, seed=0) -> pl.DataFrame:
    """Players who crouch more on average concede more (between), but crouching lowers it (within)."""
    rng = np.random.default_rng(seed)
    player = rng.integers(0, 30, n)
    level = rng.normal(0, 1, 30)
    w = rng.normal(0, 1, n)
    x = level[player] + w
    y = between * level[player] + within * w + rng.normal(0, 2, n)
    return pl.DataFrame(
        {"match_id": (player % 2).astype(np.int32), "player_id": player.astype(np.int32),
         "possession_id": rng.integers(0, 300, n).astype(np.int32), "p2": x, "progress_m": y,
         "dist_carrier_m": rng.uniform(1, 3, n), "goal_side": rng.random(n) < 0.7, "carrier_speed": rng.uniform(0, 8, n),
         "closing_speed": rng.normal(1, 1, n), "n_def_between": rng.integers(0, 6, n).astype(np.int8),
         "defender_speed": rng.uniform(0, 8, n), "carrier_x_m": rng.uniform(-50, 50, n),
         "carrier_abs_y_m": rng.uniform(0, 34, n), "phase_type": rng.choice(["a", "b"], n),
         "position_group": rng.choice(["x", "y"], n)}
    )  # fmt: skip


def test_player_effects_recover_the_within_player_effect(tmp_cfg):
    rows = synth()
    same = fit(rows, tmp_cfg, "p2", reps=100)
    sd = rows["p2"].std()
    assert same["coef"] / sd == pytest.approx(-2.0, abs=0.4) and same["hi"] < 0
    pooled = fit(rows, tmp_cfg, "p2", reps=100, player_fe=False)
    assert pooled["coef"] > 0  # without them the between-player effect flips the sign


def test_design_guards_provider_fields(tmp_cfg):
    rows = synth(n=200).with_columns(pl.lit(1.0).alias("force_backward"))
    with pytest.raises(ValueError, match="O10"):
        design(rows, tmp_cfg, ("force_backward",))
