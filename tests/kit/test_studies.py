"""Phase 8: `docs/studies.yaml` is complete, well formed and agrees with the saved results."""

import json
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
STATUSES = {"pass", "fail", "underpowered", "partial", "not_tested", "not_reached"}
CHECKS = ("measurable", "stable", "beyond_position", "placebo", "outcome")


def studies() -> list[dict]:
    return yaml.safe_load((REPO / "docs" / "studies.yaml").read_text(encoding="utf-8"))["studies"]


def test_sixteen_studies_with_every_check():
    s = studies()
    assert len(s) == 16
    assert len({x["id"] for x in s}) == 16
    for x in s:
        assert tuple(x["checks"]) == CHECKS, x["id"]
        assert set(x["checks"].values()) <= STATUSES, x["id"]
        assert x["title"] and x["finding"]


def test_no_study_survives_every_check():
    assert not any(all(v == "pass" for v in x["checks"].values()) for x in studies())


def test_linked_docs_exist():
    for x in studies():
        assert (REPO / x["results"]).exists(), x["results"]
        pre = x["pre_registered"]
        if pre and pre.startswith("docs/"):
            assert (REPO / pre).exists(), pre


@pytest.mark.parametrize("study", ["7e", "7f", "7g", "7i"])
def test_numbers_match_saved_results(study):
    path = REPO / "outputs" / f"phase{study}" / "results.json"
    if not path.exists():
        pytest.skip("real-data outputs not present")
    x = next(s for s in studies() if s["id"] == study)
    registered = json.loads(path.read_text(encoding="utf-8"))["t1"]["b"]["r_full"]
    assert x["numbers"]["r_full_b"] == pytest.approx(registered, abs=1e-4)
