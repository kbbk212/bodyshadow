import numpy as np
import polars as pl
import pytest
from conftest import AWAY, HOME, MATCH_ID

from bodyshadow.io import convert, sequences, stream
from bodyshadow.io.joints import KP_ID
from bodyshadow.io.schemas import Sequences
from bodyshadow.runtime import checkpoint as ck


def _first(cfg, **kw) -> stream.SequenceFrame:
    return next(stream.iter_by_sequence(cfg, MATCH_ID, **kw))


def test_subsample_keeps_every_fifth_pose_frame(pose_cfg):
    pf = stream.pose_lazy(pose_cfg, MATCH_ID).select("pose_frame").unique().collect()["pose_frame"]
    assert (pf % 5 == 0).all()
    assert sorted(pf.to_list()) == list(range(25, 500, 5))  # fixture pose frames 25..499


def test_pose_and_tracking_subsamples_select_same_instants(pose_cfg, make_cfg):
    trk_cfg = make_cfg({"data.pose_match_ids": [MATCH_ID], "data.geometry_source": "tracking_file"})  # fmt: skip
    a, b = _first(pose_cfg), _first(trk_cfg)
    assert np.array_equal(a.frames, b.frames) and np.array_equal(a.pose_frames, b.pose_frames)
    assert np.array_equal(a.pose_frames, a.frames * 5 // 2) and (a.frames % 2 == 0).all()
    np.testing.assert_allclose(a.ball, b.ball, atol=0.011)  # fixture writes the same ball to both


def test_dropped_joints_absent(pose_cfg):
    dropped = [KP_ID[n] for n in pose_cfg.stream.drop_keypoints]
    kps = stream.pose_lazy(pose_cfg, MATCH_ID).select("kp").unique().collect()["kp"].to_list()
    assert not set(kps) & set(dropped) and len(kps) == 29 - len(dropped)
    sf = _first(pose_cfg)
    assert sf.pose.shape[2] == len(sf.kp_names) == 23 and "lEye" not in sf.kp_names


def test_radius_filter_excludes_far_defender(pose_cfg, make_cfg):
    # sequence 0: HOME attacks, AWAY defends; closest approach to the ball: 201 4.5 m, 202 5.0 m, 203 7.0 m
    assert _first(pose_cfg).player_ids.tolist() == [201, 202, 203]
    tight = make_cfg({"data.pose_match_ids": [MATCH_ID], "stream.defender_radius_m": 6.5})
    sf = _first(tight)
    assert sf.player_ids.tolist() == [201, 202]


def test_only_defending_team_yielded_with_team_from_players_table(pose_cfg):
    for sf in stream.iter_by_sequence(pose_cfg, MATCH_ID):
        team = {0: AWAY, 1: HOME}[sf.sequence_id]
        assert sf.defending_team_id == team
        assert all(pid // 100 == (2 if team == AWAY else 1) for pid in sf.player_ids)
        ctx = sf.tracking.filter(pl.col("player_id") > 0).select("player_id", "team_id").unique()
        assert all((pid < 200) == (tid == HOME) for pid, tid in ctx.iter_rows())


def test_pose_values_and_missing_joints(pose_cfg):
    sf = _first(pose_cfg)
    fi, nose = int(np.where(sf.pose_frames == 100)[0][0]), sf.kp_names.index("nose")
    pi201, pi202, pi203 = (sf.player_ids.tolist().index(p) for p in (201, 202, 203))
    # fixture: frame 40 -> player 201 at (-2.6, -2.0), nose z = 0.05, p90 = 8 cm
    np.testing.assert_allclose(sf.pose[fi, pi201, nose], [-2.6, -2.0, 0.05], atol=0.006)
    assert sf.err[fi, pi201, nose] == pytest.approx(0.08)
    assert np.isnan(sf.pose[:, pi203]).all()  # 203 never has joints
    odd = int(np.where(sf.pose_frames == 105)[0][0])
    assert np.isnan(sf.pose[odd, pi202]).all() and not np.isnan(sf.pose[fi, pi202]).any()


def test_normalised_at_boundary(pose_cfg):
    root = pose_cfg.paths.derived_root
    seqs = convert.scan(root, "sequences", [MATCH_ID]).collect()
    flipped = seqs.with_columns(  # AWAY attacks in period 1, where it attacks -x -> rotate 180 deg
        pl.when(pl.col("period") == 1).then(AWAY).otherwise(pl.col("attacking_team_id")).cast(pl.Int32).alias("attacking_team_id"),
        pl.when(pl.col("period") == 1).then(HOME).otherwise(pl.col("defending_team_id")).cast(pl.Int32).alias("defending_team_id"),
    )  # fmt: skip
    ck.write_chunk(flipped, ck.match_path(root, "sequences", MATCH_ID), Sequences)
    sf = _first(pose_cfg)
    assert sf.defending_team_id == HOME
    fi, nose = int(np.where(sf.frames == 40)[0][0]), sf.kp_names.index("nose")
    pi = sf.player_ids.tolist().index(101)
    np.testing.assert_allclose(
        sf.pose[fi, pi, nose], [2.6, -2.0, 0.05], atol=0.006
    )  # raw (-2.6, 2.0)
    np.testing.assert_allclose(sf.ball[fi], [-2.0, -1.0, 0.11], atol=0.006)  # raw (2.0, 1.0)
    row = sf.tracking.filter((pl.col("frame") == 40) & (pl.col("player_id") == 101))
    assert row.select("x_m", "y_m").row(0) == pytest.approx((2.6, -2.0), abs=0.006)


def test_pushdown_in_plan(pose_cfg):
    plan = stream.pose_lazy(pose_cfg, MATCH_ID).explain(optimized=True)
    scan_part = plan[plan.index("SCAN") :]
    assert 'col("pose_frame") % 5' in scan_part.replace("(col", "col"), plan
    assert 'col("kp")' in scan_part, plan


def test_skip_prevents_collect(pose_cfg, monkeypatch):
    calls = {"n": 0}
    real = pl.LazyFrame.collect

    def counting(self, *a, **kw):
        calls["n"] += 1
        return real(self, *a, **kw)

    monkeypatch.setattr(pl.LazyFrame, "collect", counting)
    assert list(stream.iter_by_sequence(pose_cfg, MATCH_ID, skip=lambda m, s: True)) == []
    setup = calls["n"]
    calls["n"] = 0
    assert len(list(stream.iter_by_sequence(pose_cfg, MATCH_ID))) == 2
    assert setup <= 3 and calls["n"] > setup  # skipped sequences cost no collect


def test_no_float64_in_sequence_frame(pose_cfg):
    for table in ("pose", "tracking"):
        sf = _first(pose_cfg, table=table)
        for arr in (sf.pose, sf.err, sf.ball):
            assert arr.dtype == np.float32
        assert pl.Float64 not in sf.tracking.schema.dtypes()
    assert sf.pose.shape[2] == 0 and sf.kp_names == ()


def test_full_pose_rate_and_bad_rates(pose_cfg, make_cfg):
    sf = _first(pose_cfg, subsample_hz=25)
    assert np.array_equal(sf.pose_frames, np.arange(25, 153))  # floor frame in owned window 10..60
    with pytest.raises(ValueError, match="does not divide"):
        _first(pose_cfg, subsample_hz=10)
    with pytest.raises(ValueError, match="no pose"):
        _first(make_cfg())


def test_owned_windows_are_disjoint(pose_cfg):
    seqs = convert.scan(pose_cfg.paths.derived_root, "sequences", [MATCH_ID]).collect()
    w = sequences.owned_windows(seqs)
    assert (w["own_start"].shift(-1).drop_nulls() > w["own_end"].head(w.height - 1)).all()


def _write_pose_clean(cfg, sf) -> None:
    """Write a `pose_clean` + `pose_coverage` chunk for the frames of one streamed sequence.

    The fixture match is too synthetic to survive phase 2 cleaning, so the phase 2 output is
    written directly here: this test is about the streaming branch, not about the cleaning.
    """
    from bodyshadow.io.schemas import PoseClean, PoseCoverage

    kp_ids = [KP_ID[n] for n in ("neck", "midHip", "lHip", "rHip", "lShoulder", "rShoulder")]
    frames = sf.frames[:4]
    ff, pp, kk = np.meshgrid(frames, sf.player_ids, kp_ids, indexing="ij")
    n = ff.size
    rows = pl.DataFrame(
        {
            "match_id": pl.Series(np.full(n, MATCH_ID, np.int32)),
            "frame": pl.Series(ff.ravel().astype(np.int32)),
            "player_id": pl.Series(pp.ravel().astype(np.int32)),
            "kp": pl.Series(kk.ravel().astype(np.int8)),
            "x_cm": pl.Series(np.full(n, 100, np.int16)),
            "y_cm": pl.Series(np.full(n, 200, np.int16)),
            "z_cm": pl.Series(np.full(n, 90, np.int16)),
            "p90_err_mm": pl.Series(np.full(n, 80, np.uint16)),
            "flag_bone": pl.Series(np.zeros(n, np.uint8)),
            "flag_swap": pl.Series(np.zeros(n, bool)),
            "interpolated": pl.Series(np.zeros(n, bool)),
            "ground_offset_cm": pl.Series(np.zeros(n, np.int16)),
        }
    )
    cov_f, cov_p = np.meshgrid(frames, sf.player_ids, indexing="ij")
    m = cov_f.size
    coverage = pl.DataFrame(
        {
            "match_id": pl.Series(np.full(m, MATCH_ID, np.int32)),
            "frame": pl.Series(cov_f.ravel().astype(np.int32)),
            "player_id": pl.Series(cov_p.ravel().astype(np.int32)),
            "x_cm": pl.Series(np.full(m, 100, np.int16)),
            "y_cm": pl.Series(np.full(m, 200, np.int16)),
            "attack_sign": pl.Series(np.ones(m, np.int8)),
            "dist_ball_m": pl.Series(np.full(m, 5.0, np.float32)),
            "has_joints": pl.Series(np.ones(m, bool)),
            "core_raw_ok": pl.Series(np.ones(m, bool)),
            "error_ok": pl.Series(np.ones(m, bool)),
            "ground_ok": pl.Series(np.ones(m, bool)),
            "bone_ok": pl.Series(np.ones(m, bool)),
            "usable": pl.Series(np.arange(m) % 2 == 0),
        }
    )
    root = cfg.paths.derived_root
    ck.write_chunk(rows, ck.chunk_path(root, "pose_clean", MATCH_ID, sf.sequence_id), PoseClean)
    ck.write_chunk(
        coverage, ck.chunk_path(root, "pose_coverage", MATCH_ID, sf.sequence_id), PoseCoverage
    )


def test_iter_pose_clean_streams_the_phase_2_output(pose_cfg):
    """`table="pose_clean"` yields the cleaned 5 Hz pose plus phase 2's own usability mask."""
    for sf in stream.iter_by_sequence(pose_cfg, MATCH_ID):
        _write_pose_clean(pose_cfg, sf)

    seen = usable = 0
    for sf in stream.iter_by_sequence(pose_cfg, MATCH_ID, table="pose_clean"):
        assert sf.pose.shape[:2] == (sf.frames.size, sf.player_ids.size)
        assert sf.usable is not None and sf.usable.shape == sf.pose.shape[:2]
        assert sf.pose.dtype == np.float32
        neck = sf.pose[:, :, sf.kp_names.index("neck")]
        finite = np.isfinite(neck[..., 0])
        assert np.allclose(neck[finite], [1.0, 2.0, 0.9])  # cm -> m, not flipped again
        seen += int(finite.sum())
        usable += int(sf.usable.sum())
    assert seen > 0 and usable > 0


def test_iter_pose_clean_rejects_other_rates(pose_cfg):
    with pytest.raises(ValueError, match="only at 5 Hz"):
        next(stream.iter_by_sequence(pose_cfg, MATCH_ID, table="pose_clean", subsample_hz=25))


def _bench_in_tracking(cfg, player_id: int, last_frame: int) -> None:
    """Rewrite the tracking file so `player_id` leaves the pitch after `last_frame` (O11)."""
    path = cfg.paths.parquet_root / "tracking" / f"match_id={MATCH_ID}" / "part-0.parquet"
    df = pl.read_parquet(path)
    df.filter((pl.col("player_id") != player_id) | (pl.col("frame") <= last_frame)).write_parquet(
        path
    )


def test_on_pitch_window_from_tracking(pose_cfg):
    _bench_in_tracking(pose_cfg, 203, 30)
    win = {r[0]: r[1:] for r in stream.on_pitch(pose_cfg, MATCH_ID).iter_rows()}
    assert win[203] == (10, 30) and win[202] == (10, 199)


def test_off_pitch_pose_players_are_dropped(pose_cfg):
    # 203 is in the pose file on every frame but in the tracking file only up to frame 30
    _bench_in_tracking(pose_cfg, 203, 30)
    for sf in stream.iter_by_sequence(pose_cfg, MATCH_ID):
        late = sf.frames > 30
        if 203 in sf.player_ids.tolist():
            assert not sf.in_radius[late, sf.player_ids.tolist().index(203)].any()
        ctx = sf.tracking.filter(pl.col("player_id") == 203)
        assert (ctx["frame"] <= 30).all()
    kept = stream.keep_on_pitch(
        convert.scan(pose_cfg.paths.parquet_root, "pose_tracking", [MATCH_ID]), pose_cfg, MATCH_ID
    ).collect()
    assert (
        kept.filter(pl.col("player_id") == stream.BALL_ID).height == kept["pose_frame"].n_unique()
    )
    assert kept.filter(pl.col("player_id") == 203)["pose_frame"].max() * 2 // 5 <= 30
