import polars as pl
from conftest import MATCH_ID

from bodyshadow.io import convert


def test_convert_one_match_validates(tmp_cfg):
    rep = convert.convert_match(tmp_cfg, MATCH_ID)
    for table in convert.SMALL_TABLES + convert.TRACKING_TABLES + convert.POSE_TABLES:
        path = convert.table_path(tmp_cfg.paths.parquet_root, table, MATCH_ID)
        assert path.exists(), table
        assert not path.with_name(path.name + ".part").exists()
    assert rep.rows["pose"] > 0 and rep.stats["pitch_m"]["length"] == 104
    assert convert.is_converted(tmp_cfg, MATCH_ID, include_pose=True)


def test_parquet_dtypes_have_no_float64_and_scan_roundtrips(tmp_cfg):
    convert.convert_match(tmp_cfg, MATCH_ID)
    for table in convert.SMALL_TABLES + convert.TRACKING_TABLES + convert.POSE_TABLES:
        lf = convert.scan(tmp_cfg.paths.parquet_root, table, [MATCH_ID])
        schema = lf.collect_schema()
        assert pl.Float64 not in schema.dtypes(), table
        assert schema["match_id"] == pl.Int32
        assert lf.collect().height > 0


def test_skip_existing_leaves_pose_untouched(tmp_cfg):
    convert.convert_match(tmp_cfg, MATCH_ID)
    pose_path = convert.table_path(tmp_cfg.paths.parquet_root, "pose", MATCH_ID)
    mtime = pose_path.stat().st_mtime_ns
    convert.table_path(tmp_cfg.paths.parquet_root, "events", MATCH_ID).unlink()
    rep = convert.convert_match(tmp_cfg, MATCH_ID, skip_existing=True)
    assert "events" in rep.rows and "pose" not in rep.rows
    assert pose_path.stat().st_mtime_ns == mtime
