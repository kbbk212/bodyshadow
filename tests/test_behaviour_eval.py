"""Phase 7j: same-defender estimation, the residual bootstrap, halves, labels and the ladder."""

import numpy as np
import polars as pl
import pytest

from bodyshadow.shadow.payoff import cluster_codes, cluster_weights
from scripts.behaviour_eval import (
    BEHAVIOURS,
    Partial,
    boot_coef,
    fit,
    label,
    ladder,
    match_halves,
    nuisance,
    spec_of,
)


def synth(n=2500, within=-2.0, between=4.0, seed=0) -> pl.DataFrame:
    """Players who do x more concede more on average (between), but doing x lowers it (within)."""
    rng = np.random.default_rng(seed)
    player = rng.integers(0, 40, n)
    level = rng.normal(0, 1, 40)
    w = rng.normal(0, 1, n)
    x = level[player] + w
    y = between * level[player] + within * w + rng.normal(0, 3, n)
    return pl.DataFrame(
        {"match_id": (player % 4).astype(np.int32), "player_id": player.astype(np.int32),
         "possession_id": rng.integers(0, 800, n).astype(np.int32), "x": x, "y": y,
         "dist_carrier_m": rng.uniform(1, 9, n), "goal_side": rng.random(n) < 0.7, "carrier_speed": rng.uniform(0, 8, n),
         "closing_speed": rng.normal(1, 1, n), "n_def_between": rng.integers(0, 6, n).astype(np.int8),
         "defender_speed": rng.uniform(0, 8, n), "carrier_x_m": rng.uniform(-50, 50, n),
         "carrier_abs_y_m": rng.uniform(0, 34, n), "phase_type": rng.choice(["a", "b", "c"], n),
         "subtype": rng.choice(["p", "q"], n), "position_group": rng.choice(["u", "v"], n)}
    )  # fmt: skip


def test_player_effects_recover_the_within_effect(tmp_cfg):
    rows = synth()
    r = fit(rows, "x", "y", "e", False, tmp_cfg, reps=200)
    sd = rows["x"].std()
    assert r["coef"] / sd == pytest.approx(-2.0, abs=0.3) and r["hi"] < 0
    pooled = fit(rows, "x", "y", "e", False, tmp_cfg, reps=100, player_fe=False)
    assert pooled["coef"] > 0  # the between-player effect flips it


def test_residual_coefficient_equals_full_ols_and_bootstrap_spread_matches_refits(tmp_cfg):
    rows = synth(n=1500, seed=1)
    numeric, splines, cats = spec_of("e")
    Z = nuisance(rows, numeric, splines, cats)
    x, y = rows["x"].to_numpy(), rows["y"].to_numpy()
    p = Partial(Z)
    rx, ry = p(x), p(y)
    codes, strata = cluster_codes(rows)
    W = cluster_weights(strata, 150, 3)
    point, boot = boot_coef(rx, ry, codes, W)
    full = np.linalg.lstsq(np.column_stack([x, Z]), y, rcond=None)[0][0]
    assert point == pytest.approx(full, rel=1e-6)
    refits = []
    for w in W[:60]:
        s = np.sqrt(w[codes])
        refits.append(
            np.linalg.lstsq(np.column_stack([x, Z]) * s[:, None], y * s, rcond=None)[0][0]
        )
    assert np.std(boot[:60]) == pytest.approx(np.std(refits), rel=0.3)


def test_halves_balance_teams_and_are_reproducible():
    rows = {i: (i % 5, (i + 1) % 5) for i in range(20)}
    a, b = match_halves(rows, 43), match_halves(rows, 43)
    assert a == b and set(a.values()) == {0, 1}
    assert abs(sum(a.values()) - 10) <= 2


def q(coef=-1.0, halves=(-1.0, -1.0), neg=(-0.5, 0.5), placebo=None, monotone=True) -> dict:
    d = {"primary": {"coef": coef}, "halves": list(halves), "negative_control": {"lo": neg[0], "hi": neg[1]},
         "dose": {"monotone": monotone}}  # fmt: skip
    if placebo:
        d["placebo"] = {"lo": placebo[0], "hi": placebo[1]}
    return d


@pytest.mark.parametrize(
    ("name", "kw", "padj", "pw", "expected"),
    [
        ("E1", {}, 0.01, {0.5: 0.9}, "supported"),
        ("E1", {"neg": (0.1, 0.5)}, 0.01, {0.5: 0.9}, "situation effect"),
        ("E3", {"placebo": (-0.9, -0.1)}, 0.01, {0.5: 0.9}, "situation effect"),
        ("E2", {"monotone": False}, 0.01, {0.5: 0.9}, "situation effect"),
        ("E1", {"coef": 1.0, "halves": (1.0, 1.0)}, 0.01, {0.5: 0.9}, "opposite direction"),
        (
            "E4",
            {"coef": 1.0, "halves": (1.0, 1.0)},
            0.01,
            {0.5: 0.9},
            "supported",
        ),  # larger = later, so positive
        ("E1", {"halves": (-1.0, 1.0)}, 0.01, {0.5: 0.2}, "underpowered"),
        ("E1", {}, 0.5, {0.5: 0.9}, "not shown"),
        ("R1", {"coef": 1.0, "halves": (1.0, 1.0)}, 0.01, {2.0: 0.9}, "supported"),
        ("R2", {}, 0.5, {2.0: 0.2}, "underpowered"),
        ("E8", {}, None, {0.5: 0.9}, "replication"),
    ],
)
def test_labels(tmp_cfg, name, kw, padj, pw, expected):
    assert label(name, q(**kw), padj, pw, tmp_cfg)["label"] == expected


def test_binary_behaviours_skip_dose(tmp_cfg):
    d = q()
    d["dose"] = None
    assert label("E1", d, 0.01, {0.5: 0.9}, tmp_cfg)["label"] == "supported"


def test_ladder():
    lab = {n: {"supported": False} for n in BEHAVIOURS}
    assert (
        not ladder({"labels": lab})["stage2"]
        and "no behaviour" in ladder({"labels": lab})["action"]
    )
    lab["E1"]["supported"] = True
    assert not ladder({"labels": lab})["stage2"]
    lab["R2"]["supported"] = True
    assert ladder({"labels": lab})["stage2"]


def test_design_guards_provider_fields(tmp_cfg):
    rows = synth(n=200).with_columns(pl.lit(1.0).alias("force_backward"))
    with pytest.raises(ValueError, match="O10"):
        nuisance(rows, ("force_backward",), (("carrier_x_m", 4),), ("phase_type",))
