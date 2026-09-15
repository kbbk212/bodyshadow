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
