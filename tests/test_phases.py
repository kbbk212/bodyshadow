import polars as pl
from conftest import AWAY, HOME, MATCH_ID

from bodyshadow.io import convert, phases
from bodyshadow.io.schemas import FrameLabels
from bodyshadow.io.stream import iter_by_sequence


def _labels(cfg) -> pl.DataFrame:
    return convert.scan(cfg.paths.derived_root, "frame_labels", [MATCH_ID]).sort("frame").collect()


def test_frame_labels_on_even_frames_only(pose_cfg):
    labels = _labels(pose_cfg)
    FrameLabels.validate(labels)
    assert (labels["frame"] % 2 == 0).all()
    # fixture periods: 10..99 and 100..199 -> every even frame in them, once
    assert labels["frame"].to_list() == list(range(10, 200, 2))


def test_defending_team_is_complement(pose_cfg):
    labels = _labels(pose_cfg).drop_nulls("sequence_id")
    assert labels.filter(pl.col("frame") == 20).select("attacking_team_id", "defending_team_id").row(0) == (HOME, AWAY)  # fmt: skip
    assert labels.filter(pl.col("frame") == 150).select("attacking_team_id", "defending_team_id").row(0) == (AWAY, HOME)  # fmt: skip


def test_unassigned_frames_excluded(pose_cfg):
    labels = _labels(pose_cfg)
    gap = labels.filter(pl.col("frame").is_between(62, 108))  # between the fixture's two phases
    assert gap["sequence_id"].is_null().all() and gap["ball_x_cm"].is_null().all()
    owned = set(labels.filter(pl.col("sequence_id") == 0)["frame"].to_list())
    for sf in iter_by_sequence(pose_cfg, MATCH_ID):
        expected = set(labels.filter(pl.col("sequence_id") == sf.sequence_id)["frame"].to_list())
        assert set(sf.frames.tolist()) == expected
    assert owned == set(range(10, 61, 2))


def test_ball_from_pose_file_when_configured(pose_cfg, make_cfg):
    path = convert.table_path(pose_cfg.paths.parquet_root, "pose_tracking", MATCH_ID)
    pt = pl.read_parquet(path)
    pt = pt.with_columns(
        pl.when(pl.col("player_id") == -1).then(pl.col("y_cm") + 50).otherwise(pl.col("y_cm")).cast(pl.Int16)
    )  # fmt: skip
    pt.write_parquet(path)
    meta = convert.scan(pose_cfg.paths.parquet_root, "match_meta", [MATCH_ID]).collect()
    seqs = convert.scan(pose_cfg.paths.derived_root, "sequences", [MATCH_ID]).collect()
    tracking_cfg = make_cfg({"data.pose_match_ids": [MATCH_ID], "data.geometry_source": "tracking_file"})  # fmt: skip
    from_pose = phases.build_frame_labels(seqs, phases.ball_5hz(pose_cfg, MATCH_ID), meta, pose_cfg)
    from_trk = phases.build_frame_labels(seqs, phases.ball_5hz(tracking_cfg, MATCH_ID), meta, tracking_cfg)  # fmt: skip
    diff = (
        from_pose["ball_y_cm"].cast(pl.Int32) - from_trk["ball_y_cm"].cast(pl.Int32)
    ).drop_nulls()
    assert diff.len() > 0 and (diff == 50).all()  # both fixture phases attack +x: no sign flip


def test_frame_labels_ball_normalised(pose_cfg, make_cfg):
    meta = convert.scan(pose_cfg.paths.parquet_root, "match_meta", [MATCH_ID]).collect()
    seqs = convert.scan(pose_cfg.paths.derived_root, "sequences", [MATCH_ID]).collect()
    # make AWAY attack in period 1, where the away team attacks -x -> ball x and y flip
    flipped = seqs.with_columns(
        pl.when(pl.col("period") == 1).then(AWAY).otherwise(pl.col("attacking_team_id")).cast(pl.Int32).alias("attacking_team_id"),
        pl.when(pl.col("period") == 1).then(HOME).otherwise(pl.col("defending_team_id")).cast(pl.Int32).alias("defending_team_id"),
    )  # fmt: skip
    ball = phases.ball_5hz(pose_cfg, MATCH_ID)
    a = phases.build_frame_labels(seqs, ball, meta, pose_cfg).filter(pl.col("frame") == 40)
    b = phases.build_frame_labels(flipped, ball, meta, pose_cfg).filter(pl.col("frame") == 40)
    assert a.select("ball_x_cm", "ball_y_cm").row(0) == (200, 100)  # fixture ball (0.05 f, 1.0) m
    assert b.select("ball_x_cm", "ball_y_cm", "ball_z_cm").row(0) == (-200, -100, 11)
