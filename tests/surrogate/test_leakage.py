"""The 6a leakage checklist, one test per item (docs/phase6_features.md ticks them)."""

import shutil
from pathlib import Path

import polars as pl
import pytest
from conftest import MATCH_ID

from bodyshadow.surrogate import features as F
from bodyshadow.surrogate import kinematics as K
from bodyshadow.surrogate.targets import TARGET_COLS

POSE_DERIVED = ("pose", "pose_tracking", "pose_clean", "pose_coverage", "occlusion", "delta_v",
                "hits_store", "player_bone_medians")  # fmt: skip
ALLOWED_TABLES = {"tracking", "ball", "match_meta", "players", "frame_meta", "sequences"}
GROUP_KEYS = {"match_id", "player_id", "team_id", "sequence_id", "possession_id", "frame", "t_s"}


def test_no_forbidden_columns():
    names = set(F.FEATURES)
    assert not names & GROUP_KEYS, "group keys are never model inputs"
    assert not names & set(TARGET_COLS), "a target is never an input"
    assert not names & set(F.AUX_COLS)
    assert {s.family for s in F.FEATURES.values()} <= set(F.FAMILIES)
    assert {s.kind for s in F.FEATURES.values()} <= {"num", "bool", "cat"}


def test_feature_code_names_no_pose_table():
    for mod in (F, K):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        for table in POSE_DERIVED:
            assert f'"{table}"' not in src, f"{mod.__name__} names the pose-side table {table!r}"


def test_reads_only_its_own_match_and_2d_tables(pose_cfg, monkeypatch):
    """No pose table, and no other match: nothing computed across the training set."""
    calls = []
    real = F.scan

    def spy(root, table, match_ids=None):
        calls.append((table, None if match_ids is None else list(match_ids)))
        return real(root, table, match_ids)

    monkeypatch.setattr(F, "scan", spy)
    F.match_features(pose_cfg, MATCH_ID)
    assert calls
    assert {t for t, _ in calls} <= ALLOWED_TABLES
    assert all(ids == [MATCH_ID] for _, ids in calls)


def test_features_independent_of_pose(pose_cfg, make_cfg):
    with_pose = F.match_features(pose_cfg, MATCH_ID)
    for table in ("pose", "pose_tracking"):
        shutil.rmtree(Path(pose_cfg.paths.parquet_root) / table)
    no_pose_cfg = make_cfg({"data.pose_match_ids": []})  # same roots, not a pose match any more
    without = F.match_features(no_pose_cfg, MATCH_ID)
    assert without.equals(with_pose)


def test_runs_without_pose_table(pose_cfg):
    shutil.rmtree(Path(pose_cfg.paths.parquet_root) / "pose")
    shutil.rmtree(Path(pose_cfg.paths.parquet_root) / "pose_tracking")
    assert F.match_features(pose_cfg, MATCH_ID).height > 0


@pytest.mark.parametrize("name", ["canonical_omega", "canonical_width_m"])
def test_canonical_features_use_tracking_ball_and_config_only(name):
    assert F.FEATURES[name].source == "tracking; ball; config"


def test_canonical_features_read_only_position_and_ball(tmp_cfg):
    """Scrambling every other column (motion, flags, ids' payload) changes nothing."""
    import numpy as np

    from bodyshadow.geometry import GoalFrame, goal_grid

    goal = GoalFrame.canonical(tmp_cfg, 105.0)
    grid = goal_grid(goal, 74, 25)
    rng = np.random.default_rng(0)
    n = 12
    d = pl.DataFrame(
        {
            "match_id": pl.Series([1] * n, dtype=pl.Int32),
            "frame": pl.Series(np.repeat([0, 2, 4], 4), dtype=pl.Int32),
            "player_id": pl.Series(np.tile([1, 2, 3, 4], 3), dtype=pl.Int32),
            "x": rng.uniform(30, 50, n).astype(np.float32),
            "y": rng.uniform(-8, 8, n).astype(np.float32),
            "bx": np.repeat(rng.uniform(25, 35, 3), 4).astype(np.float32),
            "by": np.repeat(rng.uniform(-5, 5, 3), 4).astype(np.float32),
            "bz": np.full(n, 0.11, np.float32),
            "speed": rng.uniform(0, 8, n).astype(np.float32),
            "heading_cos": rng.uniform(-1, 1, n).astype(np.float32),
        }
    )
    a = F.canonical_features(d, goal, grid, tmp_cfg)
    scrambled = d.with_columns(
        pl.Series("speed", rng.uniform(0, 8, n).astype(np.float32)),
        pl.Series("heading_cos", rng.uniform(-1, 1, n).astype(np.float32)),
    )
    assert F.canonical_features(scrambled, goal, grid, tmp_cfg).equals(a)
    assert (a["canonical_omega"] > 0).any()
