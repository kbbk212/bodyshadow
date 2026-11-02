import polars as pl
import pytest
from conftest import MATCH_ID, P2_START, PLAYERS

from bodyshadow.io import raw
from bodyshadow.io.schemas import (
    BALL_ID,
    Ball,
    Events,
    FrameMeta,
    Phases,
    Players,
    Pose,
    PoseTracking,
    Tracking,
)


def _files(raw_root):
    return raw.match_files(raw_root, MATCH_ID)


def test_tracking_batches_skip_prekickoff_and_validate(raw_root):
    f = _files(raw_root)
    meta = raw.read_match_meta(f.match_json)
    stats = raw.ReadStats()
    batches = list(
        raw.iter_tracking_batches(f.tracking, MATCH_ID, raw.period_starts(meta), 10, 64, stats)
    )
    trk = pl.concat([b.tracking for b in batches])
    Tracking.validate(trk)
    Ball.validate(pl.concat([b.ball for b in batches]))
    FrameMeta.validate(pl.concat([b.frame_meta for b in batches]))
    assert stats.frames_skipped_no_period == 10
    assert trk["frame"].min() == 10 and trk.height == (200 - 10) * len(PLAYERS)
    p2 = trk.filter(pl.col("frame") == P2_START)
    assert p2["period"].unique().to_list() == [2] and p2["t_s"].unique().to_list() == [0.0]


def test_camera_corners_beyond_int16_are_kept(raw_root):
    f = _files(raw_root)
    meta = raw.read_match_meta(f.match_json)
    fm = next(
        raw.iter_tracking_batches(f.tracking, MATCH_ID, raw.period_starts(meta), 10, 500)
    ).frame_meta
    assert fm["cam_x_tl"].dtype == pl.Int32 and fm["cam_x_tl"][0] == -35401


def test_lfs_pointer_detected(tmp_path):
    p = tmp_path / "x_tracking_extrapolated.jsonl"
    p.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12\n")
    with pytest.raises(raw.RawFormatError, match="LFS pointer"):
        list(raw.iter_tracking_batches(p, 1, {1: 0}, 10, 10))


def test_pose_streams_from_zip_without_extracting(raw_root):
    f = _files(raw_root)
    before = {p for p in raw_root.rglob("*")}
    first = next(raw.iter_pose_records(f.pose_zip))
    assert first["frame"] == 25
    assert {p for p in raw_root.rglob("*")} == before  # nothing extracted


def test_macosx_member_ignored_and_null_joints_become_no_rows(raw_root):
    f = _files(raw_root)
    stats = raw.ReadStats()
    batches = list(raw.iter_pose_batches(raw.iter_pose_records(f.pose_zip), MATCH_ID, 100, stats))
    pose = pl.concat([b.pose for b in batches])
    ptrk = pl.concat([b.pose_tracking for b in batches])
    Pose.validate(pose)
    PoseTracking.validate(ptrk)
    assert 203 not in pose["player_id"].unique().to_list()  # never has joints
    assert ptrk.filter(pl.col("player_id") == 203)["has_joints"].unique().to_list() == [False]
    assert (pose.filter(pl.col("player_id") == 202)["pose_frame"] % 2).unique().to_list() == [0]
    assert ptrk.filter(pl.col("player_id") == BALL_ID).height == stats.frames_read
    assert stats.unknown_joints == {}
    assert pose["p90_err_mm"].min() == 80  # 8.0 cm -> 80 mm


def test_events_typed_and_not_renormalised(raw_root):
    ev = raw.read_events(_files(raw_root).events, MATCH_ID)
    Events.validate(ev)
    first = ev.row(0, named=True)
    assert first["player_id"] == 102 and first["player_targeted_id"] == 103  # "102.0" -> 102
    assert first["x_start_cm"] == 100 and first["high_pass"] is False
    assert ev.filter(pl.col("end_type") == "pass")["pass_outcome"].to_list() == [
        "successful",
        "unsuccessful",
    ]
    mirrored = raw.read_events(_files(raw_root).events, MATCH_ID, y_mirror=True)
    assert mirrored["y_start_cm"][0] == -first["y_start_cm"]


def test_run_fields_typed(raw_root):
    ev = raw.read_events(_files(raw_root).events, MATCH_ID)
    eng = ev.filter(pl.col("event_type") == "on_ball_engagement").row(0, named=True)
    assert eng["duration_s"] == pytest.approx(0.1)
    assert eng["targeted"] is None and eng["received"] is None and eng["dangerous"] is None


def test_engagement_fields_typed_and_only_on_engagements(raw_root):
    ev = raw.read_events(_files(raw_root).events, MATCH_ID)
    eng = ev.filter(pl.col("event_type") == "on_ball_engagement").row(0, named=True)
    assert eng["player_in_possession_id"] == 202 and eng["player_id"] == 103
    assert eng["associated_player_possession_event_id"] == "8_2"
    assert eng["force_backward"] is True and eng["beaten_by_possession"] is False
    assert eng["pressing_chain_end_type"] == "regain" and eng["goal_side_start"] is True
    assert eng["angle_of_engagement"] == pytest.approx(-44.01)
    assert eng["interplayer_distance_start_m"] == pytest.approx(3.32)
    rest = ev.filter(pl.col("event_type") != "on_ball_engagement")
    assert rest["force_backward"].null_count() == rest.height


def test_phases_and_players_tables(raw_root):
    f = _files(raw_root)
    ph = raw.read_phases(f.phases, MATCH_ID)
    Phases.validate(ph)
    assert ph["team_possession_loss"].to_list() == [True, False]
    players = raw.players_table(raw.read_match_meta(f.match_json))
    Players.validate(players)
    assert players.filter(pl.col("is_gk"))["player_id"].sort().to_list() == [101, 201]
