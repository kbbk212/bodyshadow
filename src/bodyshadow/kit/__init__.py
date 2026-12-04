"""Does your defender metric survive? (phase 8)

    from bodyshadow.kit import check
    report = check(units, cfg, outcome=outcome, placebo=["placebo_value"])
    print(report.verdict, report.to_markdown())

`units` holds one value per player per match (`UNITS_COLUMNS`); see `docs/kit.md`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from bodyshadow.config import Config
from bodyshadow.kit import checks, ladder
from bodyshadow.kit.checks import OUTCOME_COLUMNS, UNITS_COLUMNS, KitInputError

__all__ = ["OUTCOME_COLUMNS", "UNITS_COLUMNS", "KitInputError", "KitReport", "check"]


@dataclass
class KitReport:
    verdict: str
    c0: dict
    c1: dict[str, dict]
    c2: dict[float, float]
    c3: dict[str, dict]
    c4: dict | None
    name: str = "metric"
    halves: pl.DataFrame | None = field(default=None, repr=False)

    @property
    def sentence(self) -> str:
        return ladder.VERDICTS[self.verdict]

    def to_dict(self) -> dict:
        strip = lambda d: {k: v for k, v in d.items() if k != "halves"}  # noqa: E731
        return {
            "name": self.name, "verdict": self.verdict, "sentence": self.sentence, "c0": self.c0,
            "c1": {v: strip(x) for v, x in self.c1.items()}, "c2": {str(k): v for k, v in self.c2.items()},
            "c3": {c: strip(x) for c, x in self.c3.items()}, "c4": self.c4,
        }  # fmt: skip

    def to_markdown(self) -> str:
        from bodyshadow.kit.report import markdown

        return markdown(self)

    def figure(self, path: Path) -> Path:
        from bodyshadow.kit.report import figure

        return figure(self, path)


def check(
    units: pl.DataFrame,
    cfg: Config,
    outcome: pl.DataFrame | None = None,
    placebo: Sequence[str] = (),
    name: str = "metric",
) -> KitReport:
    """Run C0–C4 and the ladder on one metric."""
    u = checks.validate_units(units, placebo)
    d = checks.variants(u)
    c0 = checks.exposure(u, cfg)
    c1 = {v: checks.stability(d, v, cfg) for v in checks.VARIANTS}
    halves = c1["b"]["halves"]
    c2 = checks.power(halves, cfg)
    c3 = {}
    for col in placebo:
        dp = checks.variants(u, col)
        c3[col] = checks.stability(dp, "b", cfg)
    c4 = (
        checks.outcome_link(d, checks.validate_outcome(outcome), cfg)
        if outcome is not None
        else None
    )
    res = {"c0": c0, "c1": c1, "c2": c2, "c3": c3, "c4": c4}
    pw = cfg.kit.power
    v = ladder.verdict(res, float(pw["gate_shift_sd"]), float(pw["gate"]))
    return KitReport(v, c0, c1, c2, c3, c4, name, halves)
