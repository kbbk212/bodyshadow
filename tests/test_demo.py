"""Phase 8b: the demo and the reproduce runner."""

from pathlib import Path

import pytest
import typer

from bodyshadow.config import load_config
from scripts import reproduce, run_demo

REPO = Path(__file__).resolve().parents[1]


def test_every_build_and_eval_script_is_in_the_reproduce_plan():
    planned = {m for m, _ in reproduce.plan(reproduce.ALL)}
    scripts = {
        p.stem
        for p in (REPO / "scripts").glob("*.py")
        if p.stem.startswith("build_") or p.stem.endswith("_eval")
    }
    assert scripts <= planned, scripts - planned


def test_chain_puts_prerequisites_first_and_once():
    stages = [m for m, _ in reproduce.plan(["7g"])]
    assert (
        stages.index("build_sequences")
        < stages.index("pcoe_eval")
        < stages.index("ioe_eval")
        < stages.index("reaction_eval")
    )
    assert stages.count("build_sequences") == 1


def test_quick_path_is_tracking_only():
    assert [m for m, _ in reproduce.plan(["7m"])] == [
        "convert_match",
        "build_sequences",
        "build_backline",
        "backline_eval",
    ]


def test_unknown_study_is_refused():
    with pytest.raises(typer.BadParameter):
        reproduce.main(
            config=REPO / "configs" / "paths.demo.yaml",
            only=["9z"],
            fetch=False,
            no_pose=False,
            list_only=True,
        )


def test_studies_table_marks_every_status():
    md, studies = run_demo.studies_table()
    assert len(studies) == 16 and md.count("\n") == 17
    assert {v for s in studies for v in s["checks"].values()} <= set(run_demo.MARK)


@pytest.mark.slow
def test_demo_leagues_and_summary(tmp_path):
    cfg = load_config(REPO / "configs" / "paths.demo.yaml")
    rows = run_demo.leagues(cfg, tmp_path)
    assert [r["league"] for r in rows] == ["no_skill", "real_size", "rich"]
    for r in rows:
        assert (tmp_path / r["league"] / "report.md").exists() and (
            tmp_path / r["league"] / "figure.png"
        ).exists()
    curve = {"matches": [2, 10], "skills": [0.25], "power": {"0.25": [0.1, 0.7]}}
    text = run_demo.summary(rows, curve, run_demo.studies_table()[0], 1.0)
    assert "no_skill" in text and "two" in text
