from pathlib import Path

import pytest
import yaml

from bodyshadow.config import SECTION_KEYS, ConfigError, apply_overrides, load_config

REPO = Path(__file__).resolve().parents[1]
ENTRY = REPO / "configs" / "paths.yaml"


def _copy_configs(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    for p in (REPO / "configs").glob("*.yaml"):
        (cfg_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    return cfg_dir


def test_load_all_files():
    cfg = load_config(ENTRY)
    assert set(SECTION_KEYS) <= set(cfg.sections)
    assert cfg.data.pose_fps == 25 and cfg.data.tracking_fps == 10
    assert cfg.anthropometry.segments.torso == ("neck", "midHip", 0.14)
    assert cfg.value.sensitivity.joint_jitter == ("off", "p90")  # not YAML's boolean `off`
    assert cfg.geometry.goal_grid.nx == 74 and cfg.figures.out_dir == "docs/figures"
    assert cfg.paths.raw_root == REPO / "data" / "raw" / "opendata"
    assert isinstance(cfg.stream.drop_keypoints, tuple)


def test_config_is_read_only():
    cfg = load_config(ENTRY)
    with pytest.raises(AttributeError):
        cfg.data.pose_fps = 30


def test_unknown_key_raises(tmp_path):
    cfg_dir = _copy_configs(tmp_path)
    (cfg_dir / "pose.yaml").write_text(
        (cfg_dir / "pose.yaml").read_text(encoding="utf-8") + "\nmax_joint_eror_cm: 3\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(cfg_dir / "paths.yaml")


def test_missing_key_raises(tmp_path):
    cfg_dir = _copy_configs(tmp_path)
    text = (cfg_dir / "data.yaml").read_text(encoding="utf-8")
    (cfg_dir / "data.yaml").write_text(
        "\n".join(line for line in text.splitlines() if not line.startswith("pose_fps")),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="missing keys"):
        load_config(cfg_dir / "paths.yaml")


def test_hash_stable_across_loads_and_path_independent(tmp_path):
    a, b = load_config(ENTRY), load_config(ENTRY)
    assert a.hash() == b.hash()
    kaggle = load_config(REPO / "configs" / "paths.kaggle.yaml")
    assert kaggle.hash() == a.hash()  # data roots differ, parameters do not
    assert a.hash(["stream", "pose"]) == a.hash(["pose", "stream"]) != a.hash()
    with pytest.raises(ConfigError):
        a.hash(["no_such_section"])


@pytest.mark.parametrize("name", ["paths.kaggle.yaml", "paths.colab.yaml"])
def test_kaggle_paths_differ_only_in_roots(name):
    base = yaml.safe_load(ENTRY.read_text(encoding="utf-8"))
    other = yaml.safe_load((REPO / "configs" / name).read_text(encoding="utf-8"))
    assert set(other) == set(base)
    differing = {k for k in base if base[k] != other[k]}
    assert differing and differing <= {"raw_root", "parquet_root", "derived_root", "outputs_root"}
    assert load_config(REPO / "configs" / name).sections == load_config(ENTRY).sections


def test_overrides_apply_dotted_keys(tmp_path):
    cfg_dir = _copy_configs(tmp_path)
    entry = cfg_dir / "paths.yaml"
    entry.write_text(
        entry.read_text(encoding="utf-8")
        + "overrides:\n  value.sensitivity.lhs_draws: 5\n  geometry.goal_grid: {nx: 37, nz: 13}\n",
        encoding="utf-8",
    )
    cfg = load_config(entry)
    assert cfg.value.sensitivity.lhs_draws == 5
    assert cfg.value.sensitivity.recompute_matches == 2  # siblings untouched
    assert cfg.geometry.goal_grid.nz == 13
    assert cfg.hash() != load_config(ENTRY).hash()


@pytest.mark.parametrize(
    "key", ["value.sensitivity.lhs_draw", "nosuch.key", "value", "figures.dpi.x"]
)
def test_unknown_override_raises(key):
    base = {"value": {"sensitivity": {"lhs_draws": 50}}, "figures": {"dpi": 200}}
    with pytest.raises(ConfigError, match="override"):
        apply_overrides(base, {key: 1})
    assert base["value"]["sensitivity"]["lhs_draws"] == 50  # input never mutated
