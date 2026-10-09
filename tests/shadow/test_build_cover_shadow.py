"""Phase 7b: the `cover_*` stage runs end to end on the fixture match, resumes, and its arms run.

The fixture players stand a few metres apart, so the pass-length floor is lowered to get lanes.
"""

import polars as pl
import pytest
from conftest import MATCH_ID

from bodyshadow.io import convert
from bodyshadow.runtime import checkpoint as ck

OVERRIDES = {
    "data.pose_match_ids": [MATCH_ID],
    "pose.max_joint_err_cm": 40,
    "pose.ground_max_abs_offset_m": 5.0,
    "passblock.min_pass_length_m": 1.0,
}


@pytest.fixture
def staged_cfg(make_cfg):
    from scripts.bone_medians import run_match as medians_run
    from scripts.build_sequences import build_match
    from scripts.clean_pose import run_match as clean_run

    cfg = make_cfg(OVERRIDES)
    convert.convert_match(cfg, MATCH_ID)
    build_match(cfg, MATCH_ID)
    medians_run(cfg, MATCH_ID, cfg.paths.outputs_root)
    clean_run(cfg, MATCH_ID)
    return cfg


def test_stage_writes_valid_tables(staged_cfg):
    from scripts.build_cover_shadow import build_match

    out = build_match(staged_cfg, MATCH_ID, "possession_start", "ball", with_body=True)
    root = staged_cfg.paths.derived_root
    lanes = convert.scan(root, "cover_lanes", [MATCH_ID]).collect()
    exposure = convert.scan(root, "cover_exposure", [MATCH_ID]).collect()
    assert out["lanes"] == lanes.height > 0
    # 8_0 is a throw-in (restart), 8_2 is fully extrapolated: only 8_1 (103 -> 102) remains
    assert (out["not_restart"], out["not_fully_extrapolated"]) == (2, 1)
    assert lanes["event_id"].unique().to_list() == ["8_1"]
    assert lanes["possession_id"].min() >= 0  # the event belongs to a phase
    # the only outfield teammate of 103 is 102, the target; never the keeper 101
    assert lanes["receiver_id"].to_list() == [102] and lanes["chosen"].to_list() == [True]
    # exposure: the two outfield opponents, never their keeper; 203 is undetected in the fixture
    assert sorted(exposure["player_id"].to_list()) == [202, 203]
    assert exposure.filter(pl.col("player_id") == 203)["detected"].to_list() == [False]


def test_stage_resumes_and_arms(staged_cfg, monkeypatch):
    import scripts.build_cover_shadow as stage

    calls = []
    real = stage.build_match
    monkeypatch.setattr(stage, "build_match", lambda *a, **k: calls.append(a) or real(*a, **k))
    stage.main(config=staged_cfg.entry, match_id=None, instant=None, origin="ball",
               pose_only=False, force=False)  # fmt: skip
    root = staged_cfg.paths.derived_root
    assert ck.stage_complete(root, "cover_lanes", staged_cfg, stage.SECTIONS)
    assert len(calls) == 1 and calls[0][4] is True  # the pose match gets bodies
    stage.main(config=staged_cfg.entry, match_id=None, instant=None, origin="ball",
               pose_only=False, force=False)  # fmt: skip
    assert len(calls) == 1  # done matches are skipped
    stage.main(config=staged_cfg.entry, match_id=None, instant="pass_moment", origin="carrier",
               pose_only=False, force=False)  # fmt: skip
    assert calls[-1][4] is False  # arms skip the bodies
    arm = convert.scan(root, "cover_lanes_pass_moment_carrier", [MATCH_ID]).collect()
    assert arm["origin_is_carrier"].all()
    assert set(arm["event_id"].to_list()) == {"8_1"}  # only the possession ending in a pass


def test_bodies_at_an_instant(staged_cfg):
    """Fixture pose: 202 has joints on even pose frames only (frame 32 -> pose frame 80), 203 none.

    A body at an instant between two 5 Hz frames needs both; one on the 5 Hz grid needs one. The
    re-normalisation puts the body where the instant's sign says, whatever `pose_clean` used.
    """
    import numpy as np

    from scripts.build_cover_shadow import Bodies, instant_bodies

    bodies = Bodies(staged_cfg, MATCH_ID, {30, 32, 34})
    defs = pl.DataFrame(
        {"receiver_id": [102, 102], "player_id": [202, 203], "along": [0.5, 0.5],
         "perp_dist_m": [0.2, 0.2], "defender_detected": [True, False], "ux": [1.0, 1.0],
         "uy": [0.0, 0.0]},
        schema_overrides={"receiver_id": pl.Int32, "player_id": pl.Int32, "along": pl.Float32,
                          "perp_dist_m": pl.Float32, "ux": pl.Float32, "uy": pl.Float32},
    )  # fmt: skip
    origin = np.zeros(2, np.float32)
    on_grid = instant_bodies(bodies, {"frame": 32}, 1, defs, origin, staged_cfg)
    w202 = on_grid.filter(pl.col("player_id") == 202)
    w203 = on_grid.filter(pl.col("player_id") == 203)
    assert w203["width_measured_m"].null_count() == 1  # no joints: null, never the dot
    assert w203["width_canonical_m"].null_count() == 1
    between = instant_bodies(bodies, {"frame": 31}, 1, defs, origin, staged_cfg)
    assert between.filter(pl.col("player_id") == 202)["width_measured_m"].null_count() == 0
    half = Bodies(staged_cfg, MATCH_ID, {32})  # frame 31 needs frame 30 as well
    gap = instant_bodies(half, {"frame": 31}, 1, defs, origin, staged_cfg)
    assert gap["width_measured_m"].null_count() == 2
    if w202["width_measured_m"].null_count() == 0:  # usable under the relaxed fixture rule
        assert w202["width_full_m"][0] >= w202["width_measured_m"][0] - 1e-6
    kp_pos, _ = bodies.instant(32, np.array([202], np.int32), 1)
    kp_neg, _ = bodies.instant(32, np.array([202], np.int32), -1)
    np.testing.assert_allclose(kp_neg[..., :2], -kp_pos[..., :2])
    np.testing.assert_allclose(kp_neg[..., 2], kp_pos[..., 2])
