import json
from pathlib import Path

import polars as pl
import pytest

from bodyshadow.config import load_config
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import FrameLabels
from bodyshadow.runtime import checkpoint as ck

REPO = Path(__file__).resolve().parents[1]


def _cfg(tmp_path: Path, overrides: str = ""):
    entry = tmp_path / "entry" / "paths.test.yaml"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        f"config_dir: {(REPO / 'configs').as_posix()}\n"
        f"raw_root: {(tmp_path / 'raw').as_posix()}\n"
        f"parquet_root: {(tmp_path / 'parquet').as_posix()}\n"
        f"derived_root: {(tmp_path / 'derived').as_posix()}\n"
        f"outputs_root: {(tmp_path / 'outputs').as_posix()}\n"
        f"synthetic_root: {(tmp_path / 'synthetic').as_posix()}\n"
        "use_synthetic: true\n" + overrides,
        encoding="utf-8",
    )
    return load_config(entry)


def _labels(match_id: int, frames: list[int]) -> pl.DataFrame:
    n = len(frames)
    return pl.DataFrame(
        {
            "match_id": [match_id] * n,
            "frame": frames,
            "sequence_id": [1] * n,
            "possession_id": [0] * n,
            "attacking_team_id": [10] * n,
            "defending_team_id": [20] * n,
            "ball_x_cm": [100] * n,
            "ball_y_cm": [-50] * n,
            "ball_z_cm": [11] * n,
            "ball_detected": [True] * n,
        },
    ).cast(
        {
            "match_id": pl.Int32, "frame": pl.Int32, "sequence_id": pl.Int32,
            "possession_id": pl.Int32, "attacking_team_id": pl.Int32,
            "defending_team_id": pl.Int32, "ball_x_cm": pl.Int16, "ball_y_cm": pl.Int16,
            "ball_z_cm": pl.Int16,
        }
    )  # fmt: skip


def test_chunk_path_layout_is_hive(tmp_path):
    p = ck.chunk_path(tmp_path, "frame_labels", 1925299, 42)
    assert p == tmp_path / "frame_labels" / "match_id=1925299" / "seq-000042.parquet"
    with pytest.raises(ValueError):
        ck.chunk_path(tmp_path, "../oops", 1, 1)


def test_tmp_file_not_counted_done(tmp_path):
    p = ck.chunk_path(tmp_path, "frame_labels", 1, 3)
    p.parent.mkdir(parents=True)
    p.with_suffix(".tmp").write_bytes(b"half a parquet file")
    assert not ck.chunk_done(p)
    ck.write_chunk(_labels(1, [0, 2]), p, FrameLabels)
    assert ck.chunk_done(p) and not p.with_suffix(".tmp").exists()


def test_write_chunk_roundtrips_through_scan(tmp_path):
    for sid, frames in [(1, [0, 2]), (2, [4, 6, 8])]:
        ck.write_chunk(_labels(7, frames), ck.chunk_path(tmp_path, "frame_labels", 7, sid))
    out = scan(tmp_path, "frame_labels", [7]).sort("frame").collect()
    assert out["frame"].to_list() == [0, 2, 4, 6, 8]
    assert out["match_id"].unique().to_list() == [7] and out["ball_x_cm"].dtype == pl.Int16


def test_write_chunk_validates_and_leaves_nothing_on_failure(tmp_path):
    p = ck.chunk_path(tmp_path, "frame_labels", 1, 1)
    with pytest.raises(Exception, match="frame_is_even"):
        ck.write_chunk(_labels(1, [1]), p, FrameLabels)
    assert not p.exists() and not p.with_suffix(".tmp").exists()
    with pytest.raises(Exception, match="float64"):
        ck.write_chunk(pl.DataFrame({"a": [1.0]}), p)


def test_resume_skips_done_chunks(tmp_path):
    cfg = _cfg(tmp_path)
    root = cfg.paths.derived_root
    computed: list[int] = []

    def run(crash_at: int | None = None) -> None:
        ck.begin_stage(root, "frame_labels", cfg)
        for sid in range(5):
            p = ck.chunk_path(root, "frame_labels", 1, sid)
            if ck.chunk_done(p):
                continue
            if sid == crash_at:
                raise KeyboardInterrupt  # killed mid-stage
            computed.append(sid)
            ck.write_chunk(_labels(1, [2 * sid]), p, FrameLabels)
        ck.mark_stage_success(root, "frame_labels", 5, cfg)

    with pytest.raises(KeyboardInterrupt):
        run(crash_at=3)
    assert not ck.stage_complete(root, "frame_labels", cfg)
    run()
    assert computed == [0, 1, 2, 3, 4]  # 0-2 before the kill, only 3-4 after
    assert ck.stage_complete(root, "frame_labels", cfg)


def test_config_hash_change_invalidates_stage(tmp_path):
    cfg = _cfg(tmp_path)
    root = cfg.paths.derived_root
    ck.begin_stage(root, "frame_labels", cfg, sections=["stream"])
    p = ck.chunk_path(root, "frame_labels", 1, 0)
    ck.write_chunk(_labels(1, [0]), p)
    ck.mark_stage_success(root, "frame_labels", 1, cfg, sections=["stream"])

    unrelated = _cfg(tmp_path, "overrides:\n  figures.dpi: 72\n")
    assert ck.stage_complete(root, "frame_labels", unrelated, sections=["stream"])
    ck.begin_stage(root, "frame_labels", unrelated, sections=["stream"])  # no error, chunks kept

    changed = _cfg(tmp_path, "overrides:\n  stream.defender_radius_m: 15.0\n")
    assert not ck.stage_complete(root, "frame_labels", changed, sections=["stream"])
    with pytest.raises(ck.StaleStageError, match="--force"):
        ck.begin_stage(root, "frame_labels", changed, sections=["stream"])
    assert ck.chunk_done(p)

    ck.begin_stage(root, "frame_labels", changed, force=True, sections=["stream"])
    assert not ck.chunk_done(p)
    assert not ck.stage_complete(root, "frame_labels", changed, sections=["stream"])


def test_success_marker_records_provenance(tmp_path):
    cfg = _cfg(tmp_path)
    path = ck.mark_stage_success(cfg.paths.derived_root, "occlusion", 123, cfg)
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["rows"] == 123 and rec["config_hash"] == cfg.hash()
    assert len(rec["git_sha"]) == 40 or rec["git_sha"] == "unknown"
