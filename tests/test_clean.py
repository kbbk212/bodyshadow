import numpy as np
import polars as pl
import pytest
from conftest import MATCH_ID
from pose_synth import KP_NAMES, walk

from bodyshadow.io import convert
from bodyshadow.io.schemas import BoneCV, PlayerBoneMedians, PoseClean, PoseCoverage
from bodyshadow.io.stream import SequenceFrame
from bodyshadow.pose.clean import clean_sequence


def _sequence_frame(pose: np.ndarray) -> SequenceFrame:
    F, P = pose.shape[:2]
    pose_frames = np.arange(100, 100 + F, dtype=np.int32)
    ids = np.arange(1, P + 1, dtype=np.int32)
    ff, pp = np.meshgrid(pose_frames, ids, indexing="ij")
    hip = pose[:, :, KP_NAMES.index("midHip")]
    tracking = pl.DataFrame(
        {
            "frame": (ff * 2 // 5).ravel().astype(np.int32),
            "pose_frame": ff.ravel(),
            "player_id": pp.ravel(),
            "team_id": np.full(F * P, 22, dtype=np.int32),
            "x_m": hip[..., 0].ravel(),
            "y_m": hip[..., 1].ravel(),
            "z_m": np.full(F * P, np.nan, dtype=np.float32),
            "is_detected": np.ones(F * P, dtype=bool),
        }
    )
    return SequenceFrame(
        match_id=1, sequence_id=3, period=1, attacking_team_id=11, defending_team_id=22,
        possession_id=0, attack_sign=1, frames=pose_frames * 2 // 5, pose_frames=pose_frames,
        player_ids=ids, in_radius=np.ones((F, P), dtype=bool), pose=pose,
        err=np.full(pose.shape[:3], 0.10, dtype=np.float32), kp_names=KP_NAMES,
        tracking=tracking, ball=np.zeros((F, 3), dtype=np.float32),
        ball_detected=np.ones(F, dtype=bool),
    )  # fmt: skip


def test_bone_cv_decreases_on_noisy_synthetic(tmp_cfg):
    res = clean_sequence(_sequence_frame(walk(250, players=2, noise_m=0.03, seed=5)), None, tmp_cfg)
    BoneCV.validate(res.bone_cv)
    PoseClean.validate(res.rows)
    PoseCoverage.validate(res.coverage)
    s = res.bone_cv.group_by("bone").agg(pl.exclude("match_id", "sequence_id", "player_id").cast(pl.Float64).sum())  # fmt: skip

    def cv(stage: str, n: str):
        mean = s[f"sum_{stage}"].to_numpy() / s[n].to_numpy()
        return np.sqrt(np.maximum(s[f"sumsq_{stage}"].to_numpy() / s[n].to_numpy() - mean**2, 0)) / mean  # fmt: skip

    # synthetic noise is white, so even light smoothing lowers the spread of bone lengths
    assert np.median(cv("clean", "n_clean")) < 0.85 * np.median(cv("raw", "n_raw"))
    assert np.median(cv("clean_both", "n_both")) < 0.85 * np.median(cv("raw_both", "n_both"))
    assert (s["n_both"] <= s["n_raw"]).all()


def test_rows_are_5hz_anchored_and_usable(tmp_cfg):
    res = clean_sequence(_sequence_frame(walk(100)), None, tmp_cfg)
    assert (res.rows["frame"] % 2 == 0).all()
    assert res.rows["frame"].n_unique() == 20  # pose frames 100..199 -> 20 aligned instants
    assert res.coverage["usable"].all() and res.coverage.height == 20
    feet = res.rows.filter(pl.col("kp").is_in([25, 26]))  # big toes
    assert feet["z_cm"].min() == pytest.approx(3, abs=1)  # anchored to ground_joint_height_m


def test_missing_core_and_no_feet_are_unusable(tmp_cfg):
    pose = walk(100)
    pose[:, 0, KP_NAMES.index("lKnee")] = np.nan  # thigh endpoint missing for the whole run
    res = clean_sequence(_sequence_frame(pose), None, tmp_cfg)
    assert not res.coverage["usable"].any() and res.coverage["error_ok"].all()
    feetless = walk(100)
    feetless[:, :, [KP_NAMES.index(j) for j in ("lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")]] = np.nan  # fmt: skip
    res = clean_sequence(_sequence_frame(feetless), None, tmp_cfg)
    assert res.rows.height == 0 and not res.coverage["ground_ok"].any()


def test_scripts_run_on_fixture(make_cfg):
    from scripts.bone_medians import run_match as medians_run
    from scripts.build_sequences import build_match
    from scripts.clean_pose import run_match as clean_run

    # fixture joints are not a real body: errors are 8 + i cm (up to 36 cm) and the feet sit ~1.3 m
    # up, so relax the error threshold and the ground-offset cap or every frame is rejected
    cfg = make_cfg(
        {
            "data.pose_match_ids": [MATCH_ID],
            "pose.max_joint_err_cm": 40,
            "pose.ground_max_abs_offset_m": 5.0,
        }
    )
    convert.convert_match(cfg, MATCH_ID)
    build_match(cfg, MATCH_ID)
    stats = medians_run(cfg, MATCH_ID, cfg.paths.outputs_root)
    assert stats["sequences_computed"] == 2
    root = cfg.paths.derived_root
    medians = convert.scan(root, "player_bone_medians", [MATCH_ID]).collect()
    PlayerBoneMedians.validate(medians.with_columns(pl.col("bone").cast(pl.Categorical)))
    assert set(medians["bone"]) == set(cfg.anthropometry.segments)  # all 12 bones per player
    out = clean_run(cfg, MATCH_ID)
    assert out["sequences_computed"] == 2 and out["rows_written"] > 0
    clean = convert.scan(root, "pose_clean", [MATCH_ID]).collect()
    assert (clean["frame"] % 2 == 0).all() and clean["kp"].n_unique() == 23
    again = clean_run(cfg, MATCH_ID)  # resumable: everything already done
    assert again["sequences_computed"] == 0
