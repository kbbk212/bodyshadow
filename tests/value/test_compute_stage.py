"""Phase 5b: the `delta_v` stage runs end to end on the fixture match, resumes, and its arms run."""

import numpy as np
import polars as pl
import pytest
from conftest import MATCH_ID

from bodyshadow.io import convert
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.value.hits_store import iter_chunks


@pytest.fixture
def staged_cfg(make_cfg):
    """Fixture match through Phase 2. The fixture ball stays near the halfway line, so the shot
    range is opened up to make its frames shooting-zone frames."""
    from scripts.bone_medians import run_match as medians_run
    from scripts.build_sequences import build_match
    from scripts.clean_pose import run_match as clean_run

    def make(extra=None):
        return make_cfg(
            {
                "data.pose_match_ids": [MATCH_ID],
                "pose.max_joint_err_cm": 40,
                "pose.ground_max_abs_offset_m": 5.0,
                "value.max_shot_distance_m": 120.0,
                **(extra or {}),
            }
        )

    cfg = make()
    convert.convert_match(cfg, MATCH_ID)
    build_match(cfg, MATCH_ID)
    medians_run(cfg, MATCH_ID, cfg.paths.outputs_root)
    clean_run(cfg, MATCH_ID)
    return make


def test_stage_runs_and_resumes(staged_cfg):
    from scripts.compute_xgppos import run_match

    cfg = staged_cfg()
    out = run_match(cfg, MATCH_ID)
    assert out["sequences_computed"] == 2
    root = cfg.paths.derived_root
    dv = convert.scan(root, "delta_v", [MATCH_ID]).collect()
    assert out["rows_written"] == dv.height
    assert dv.height > 0
    both = dv.drop_nulls("dV")
    np.testing.assert_allclose(both["dV_size"] + both["dV_posture"], both["dV"], atol=1e-6)
    assert (dv.filter(pl.col("culled"))["dV"].fill_null(0.0) == 0).all()
    chunks = list(iter_chunks(root, "delta_v", [MATCH_ID]))
    assert sum(c.frames.size for c in chunks) == out["shooting_zone_frames"]
    again = run_match(cfg, MATCH_ID)
    assert again["sequences_computed"] == 0
    assert ck.chunk_done(ck.chunk_path(root, "delta_v", MATCH_ID, 0))


@pytest.mark.parametrize(
    "arm",
    [
        {"pose.ground_anchor": "none"},
        {"value.joint_jitter": "p90"},
        {"geometry.ball_z_mode": "ground"},
        {"anthropometry.canonical_stance.facing": "goal_line_normal"},
        {"anthropometry.canonical_stance.anchor": "pelvis"},
    ],
)
def test_recompute_arms_run(staged_cfg, arm):
    from scripts.compute_xgppos import run_match

    out = run_match(staged_cfg(arm), MATCH_ID, stage="delta_v_arm")
    assert out["sequences_computed"] == 2
