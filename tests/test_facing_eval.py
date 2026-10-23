"""Phase 7c decision ladder (`scripts.facing_eval.verdicts`), as pre-registered in §3.3 and §7."""

import pytest

from scripts.facing_eval import verdicts


def res(h1=(-0.5, -0.9, -0.1), placebo=(0.0, -0.3, 0.3), share=0.9, h2=(-0.3, -0.5, -0.1),
        power=0.8) -> dict:  # fmt: skip
    ci = lambda t: {"coef": t[0], "lo": t[1], "hi": t[2]}  # noqa: E731
    return {
        "h1": ci(h1),
        "placebo": ci(placebo),
        "lomo": {"share_negative": share},
        "h2": {"F": {"position_removed": {"r": h2[0], "lo": h2[1], "hi": h2[2]}}},
        "mde": {"power": {1.0: power}},
    }


@pytest.mark.parametrize(
    ("kw", "verdict"),
    [
        ({}, "positive"),
        ({"h2": (-0.1, -0.3, 0.1)}, "moment, not player"),
        ({"placebo": (-0.4, -0.7, -0.1)}, "negative"),  # placebo not null -> H1 fails
        ({"share": 0.75}, "negative"),  # fewer than 80 % of LOMO fits negative
        ({"h1": (0.2, -0.1, 0.5)}, "negative"),
        ({"h1": (0.2, -0.1, 0.5), "power": 0.3}, "underpowered"),
    ],
)
def test_ladder(tmp_cfg, kw, verdict):
    assert verdicts(res(**kw), tmp_cfg)["verdict"] == verdict
