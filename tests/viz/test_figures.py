"""Phase 9: both README figures build from committed files only, at the configured size."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml
from PIL import Image

from bodyshadow.config import load_config
from bodyshadow.viz.figures import GROUPS, figure1, figure2

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO / "configs" / "paths.yaml")


def test_sources_are_committed_files(cfg):
    for key in ("studies", "curve"):
        p = cfg.root / cfg.figures[key]
        assert p.exists(), p
        assert not str(cfg.figures[key]).startswith(("data/", "outputs/")), key


def test_every_study_has_a_group(cfg):
    studies = yaml.safe_load((cfg.root / cfg.figures.studies).read_text(encoding="utf-8"))[
        "studies"
    ]
    assert {s["group"] for s in studies} <= set(GROUPS)


def test_curve_matches_the_demo_when_present(cfg):
    demo = REPO / "outputs" / "demo" / "matches_needed.json"
    if not demo.exists():
        pytest.skip("demo not run")
    a = json.loads(demo.read_text(encoding="utf-8"))
    b = json.loads((cfg.root / cfg.figures.curve).read_text(encoding="utf-8"))
    assert {k: a[k] for k in ("matches", "skills", "power")} == {
        k: b[k] for k in ("matches", "skills", "power")
    }


def test_both_figures_build_at_width_and_close(cfg, tmp_path):
    w, dpi = int(cfg.figures.width_px), int(cfg.figures.dpi)
    studies = yaml.safe_load((cfg.root / cfg.figures.studies).read_text(encoding="utf-8"))[
        "studies"
    ]
    curve = json.loads((cfg.root / cfg.figures.curve).read_text(encoding="utf-8"))
    before = len(plt.get_fignums())
    p1 = figure1(studies, tmp_path / "f1.png", width_px=w, dpi=dpi)
    p2 = figure2(curve, tmp_path / "f2.png", width_px=w, dpi=dpi)
    assert len(plt.get_fignums()) == before
    for p in (p1, p2):
        with Image.open(p) as im:
            assert abs(im.size[0] - w) <= 2, im.size
