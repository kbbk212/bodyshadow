"""Raw SkillCorner files → Hive-partitioned Parquet, validated with pandera.

Layout: `{parquet_root}/{table}/match_id={id}/part-0.parquet`, zstd, one file per table per match,
row groups of ~`ROW_GROUP_ROWS` rows. The `match_id` column lives in the path (scan with
`hive_partitioning=True`), not in the file. Each file is written to `.part` and renamed on success,
so a killed conversion never leaves a table that looks complete.
"""

import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from bodyshadow.config import Config
from bodyshadow.io import raw
from bodyshadow.io.dtypes import assert_no_float64
from bodyshadow.io.schemas import RAW_TABLES
from bodyshadow.runtime.memory import assert_available_ram

ROW_GROUP_ROWS = 2_000_000
PARTITION_COL = "match_id"


def table_path(parquet_root: Path, table: str, match_id: int) -> Path:
    return Path(parquet_root) / table / f"{PARTITION_COL}={match_id}" / "part-0.parquet"


def scan(parquet_root: Path, table: str, match_ids: list[int] | None = None) -> pl.LazyFrame:
    """Lazy scan of a table across matches; the match filter is applied first (pushdown)."""
    lf = pl.scan_parquet(
        Path(parquet_root) / table / "**" / "*.parquet",
        hive_partitioning=True,
        hive_schema={PARTITION_COL: pl.Int32},
    )
    if match_ids is not None:
        lf = lf.filter(pl.col(PARTITION_COL).is_in(match_ids))
    return lf


class TableWriter:
    """Validate, buffer and append batches to one Parquet file; atomic rename on close."""

    def __init__(self, path: Path, table: str):
        self.path = Path(path)
        self.table = table
        self.model = RAW_TABLES[table]
        self.part = self.path.with_name(self.path.name + ".part")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: pq.ParquetWriter | None = None
        self._buf: list[pl.DataFrame] = []
        self._buf_rows = 0
        self.rows = 0

    def write(self, df: pl.DataFrame) -> None:
        if df.height == 0:
            return
        self.model.validate(df)
        assert_no_float64(df)
        # Categoricals are written as plain strings: Parquet dictionary-encodes them anyway, and
        # polars cannot decode the dictionary pages pyarrow writes for per-batch categoricals.
        cats = [c for c, dt in df.schema.items() if dt == pl.Categorical]
        df = df.with_columns(pl.col(cats).cast(pl.String)) if cats else df
        self._buf.append(df.drop(PARTITION_COL))
        self._buf_rows += df.height
        if self._buf_rows >= ROW_GROUP_ROWS:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        table = pl.concat(self._buf, how="vertical").to_arrow()
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.part, table.schema, compression="zstd")
        self._writer.write_table(table, row_group_size=ROW_GROUP_ROWS)
        self.rows += table.num_rows
        self._buf, self._buf_rows = [], 0

    def close(self) -> int:
        self._flush()
        if self._writer is None:  # nothing written: still leave a valid empty table? no — skip
            return 0
        self._writer.close()
        os.replace(self.part, self.path)
        return self.rows

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.close()
        self.part.unlink(missing_ok=True)


@dataclass
class ConvertReport:
    match_id: int
    rows: dict[str, int] = field(default_factory=dict)
    raw_bytes: dict[str, int] = field(default_factory=dict)
    parquet_bytes: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    stats: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _write_small(cfg: Config, table: str, df: pl.DataFrame, match_id: int, rep: ConvertReport):
    w = TableWriter(table_path(cfg.paths.parquet_root, table, match_id), table)
    try:
        w.write(df)
        rep.rows[table] = w.close()
    except BaseException:
        w.abort()
        raise
    rep.parquet_bytes[table] = table_path(cfg.paths.parquet_root, table, match_id).stat().st_size


SMALL_TABLES = ("players", "match_meta", "events", "phases")
TRACKING_TABLES = ("tracking", "ball", "frame_meta")
POSE_TABLES = ("pose", "pose_tracking")


def _exists(cfg: Config, match_id: int, tables: tuple[str, ...]) -> bool:
    return all(table_path(cfg.paths.parquet_root, t, match_id).exists() for t in tables)


def convert_match(
    cfg: Config, match_id: int, include_pose: bool = True, skip_existing: bool = False
) -> ConvertReport:
    """Convert one match's raw files to the raw-derived Parquet tables.

    With `skip_existing`, each table group (small / tracking / pose) whose outputs all exist is
    left alone — so a fix to one group does not force the slow pose conversion to re-run.
    """
    files = raw.match_files(cfg.paths.raw_root, match_id, cfg.data.pose_dir)
    rep = ConvertReport(match_id)
    batch_frames = int(cfg.runtime.convert_batch_frames)

    meta = raw.read_match_meta(files.match_json)
    # Pitch size varies by stadium (104/105/106 m in this data): it is recorded per match in
    # `match_meta`, and geometry reads the goal position from there, not from pitch.yaml.
    rep.stats["pitch_m"] = {"length": meta["pitch_length"], "width": meta["pitch_width"]}
    if not (skip_existing and _exists(cfg, match_id, SMALL_TABLES)):
        t0 = time.perf_counter()
        _write_small(cfg, "players", raw.players_table(meta), match_id, rep)
        _write_small(cfg, "match_meta", raw.match_meta_table(meta), match_id, rep)
        events = raw.read_events(files.events, match_id, y_mirror=bool(cfg.data.event_y_mirror))
        _write_small(cfg, "events", events, match_id, rep)
        _write_small(cfg, "phases", raw.read_phases(files.phases, match_id), match_id, rep)
        rep.seconds["small_tables"] = round(time.perf_counter() - t0, 2)
        rep.raw_bytes["events"] = files.events.stat().st_size
        rep.raw_bytes["phases"] = files.phases.stat().st_size

    if not (skip_existing and _exists(cfg, match_id, TRACKING_TABLES)):
        _convert_tracking(cfg, files, meta, match_id, batch_frames, rep)
    if (
        include_pose
        and files.pose_zip is not None
        and not (skip_existing and _exists(cfg, match_id, POSE_TABLES))
    ):
        _convert_pose(cfg, files, match_id, batch_frames, rep)
    return rep


def _convert_tracking(cfg, files, meta, match_id, batch_frames, rep: ConvertReport) -> None:
    """tracking (10 fps) -> tracking, ball, frame_meta."""
    t0 = time.perf_counter()
    stats = raw.ReadStats()
    writers = {
        t: TableWriter(table_path(cfg.paths.parquet_root, t, match_id), t)
        for t in ("tracking", "ball", "frame_meta")
    }
    try:
        for batch in raw.iter_tracking_batches(
            files.tracking, match_id, raw.period_starts(meta), cfg.data.tracking_fps,
            batch_frames, stats,
        ):  # fmt: skip
            assert_available_ram(cfg.runtime.min_free_ram_gb, f"convert tracking {match_id}")
            writers["tracking"].write(batch.tracking)
            writers["ball"].write(batch.ball)
            writers["frame_meta"].write(batch.frame_meta)
        for t, w in writers.items():
            rep.rows[t] = w.close()
            rep.parquet_bytes[t] = table_path(cfg.paths.parquet_root, t, match_id).stat().st_size
    except BaseException:
        for w in writers.values():
            w.abort()
        raise
    rep.seconds["tracking"] = round(time.perf_counter() - t0, 2)
    rep.raw_bytes["tracking"] = files.tracking.stat().st_size
    rep.stats["tracking"] = asdict(stats)


def _convert_pose(cfg, files, match_id, batch_frames, rep: ConvertReport) -> None:
    """pose (25 fps) -> pose, pose_tracking."""
    t0 = time.perf_counter()
    stats = raw.ReadStats()
    writers = {
        t: TableWriter(table_path(cfg.paths.parquet_root, t, match_id), t) for t in POSE_TABLES
    }
    try:
        for batch in raw.iter_pose_batches(
            raw.iter_pose_records(files.pose_zip), match_id, batch_frames, stats
        ):
            assert_available_ram(cfg.runtime.min_free_ram_gb, f"convert pose {match_id}")
            writers["pose"].write(batch.pose)
            writers["pose_tracking"].write(batch.pose_tracking)
        for t, w in writers.items():
            rep.rows[t] = w.close()
            rep.parquet_bytes[t] = table_path(cfg.paths.parquet_root, t, match_id).stat().st_size
    except BaseException:
        for w in writers.values():
            w.abort()
        raise
    rep.seconds["pose"] = round(time.perf_counter() - t0, 2)
    rep.raw_bytes["pose_zip"] = files.pose_zip.stat().st_size
    rep.stats["pose"] = asdict(stats)


def is_converted(cfg: Config, match_id: int, include_pose: bool) -> bool:
    tables = SMALL_TABLES + TRACKING_TABLES
    files = raw.match_files(cfg.paths.raw_root, match_id, cfg.data.pose_dir)
    if include_pose and files.pose_zip is not None:
        tables += POSE_TABLES
    return _exists(cfg, match_id, tables)
