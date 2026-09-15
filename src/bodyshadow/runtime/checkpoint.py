"""Checkpoint protocol: one Parquet chunk per sequence, atomic writes, config-hash stage markers.

Layout under `derived_root`:

    {stage}/match_id={id}/seq-{sequence_id:06d}.parquet   one chunk per sequence (phase of play)
    {stage}/_STARTED.json                                  config hash the chunks are computed with
    {stage}/_SUCCESS.json                                  row count, config hash, git SHA

The layout is the same Hive layout as the raw tables, so `io.convert.scan(derived_root, stage)`
reads a stage. A chunk is written to `.tmp`, fsynced and renamed, so a killed process never leaves
a file that looks done. A stage loop is:

    begin_stage(root, stage, cfg, force, sections)
    for each sequence: if chunk_done(p): continue; ...; write_chunk(df, p, Schema)
    mark_stage_success(root, stage, rows, cfg, sections)

Chunks computed under a different config hash are never mixed with new ones: `begin_stage` raises
`StaleStageError` until the caller passes `--force`, which deletes the stage directory.
"""

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path

import pandera.polars as pa
import polars as pl

from bodyshadow.config import Config
from bodyshadow.io.dtypes import assert_no_float64

STARTED = "_STARTED.json"
SUCCESS = "_SUCCESS.json"
PARTITION_COL = "match_id"
_STAGE_RE = re.compile(r"^[a-z0-9_]+$")


class StaleStageError(RuntimeError):
    """Existing chunks were computed with a different config."""


def stage_dir(root: Path, stage: str) -> Path:
    if not _STAGE_RE.match(stage):
        raise ValueError(f"stage name must match {_STAGE_RE.pattern}, got {stage!r}")
    return Path(root) / stage


def chunk_path(root: Path, stage: str, match_id: int, sequence_id: int) -> Path:
    return stage_dir(root, stage) / f"{PARTITION_COL}={match_id}" / f"seq-{sequence_id:06d}.parquet"


def match_path(root: Path, stage: str, match_id: int) -> Path:
    """Per-match tables (`sequences`, `frame_labels`): one file per match, like the raw tables."""
    return stage_dir(root, stage) / f"{PARTITION_COL}={match_id}" / "part-0.parquet"


def chunk_done(path: Path) -> bool:
    """True iff the final chunk exists; a leftover `.tmp` from a killed run never counts."""
    return Path(path).is_file()


def write_chunk(
    df: pl.DataFrame, path: Path, schema: type[pa.DataFrameModel] | None = None
) -> None:
    """Validate, then write atomically: `.tmp` -> fsync -> `os.replace` onto the final path.

    `match_id` lives in the partition directory, so the column is dropped from the file.
    """
    path = Path(path)
    if schema is not None:
        # Categoricals are stored as strings, so a table read back holds String where the schema
        # says Categorical: restore the declared type before validating.
        declared = {n: str(c.dtype) for n, c in schema.to_schema().columns.items()}
        restore = [
            n
            for n, dt in df.schema.items()
            if dt == pl.String and declared.get(n, "").startswith("Categorical")
        ]
        if restore:
            df = df.with_columns(pl.col(restore).cast(pl.Categorical))
        schema.validate(df)
    assert_no_float64(df)
    # Categoricals as strings, as in io.convert: polars cannot read pyarrow's per-file dictionaries.
    cats = [c for c, dt in df.schema.items() if dt == pl.Categorical]
    if cats:
        df = df.with_columns(pl.col(cats).cast(pl.String))
    if PARTITION_COL in df.columns:
        df = df.drop(PARTITION_COL)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("wb") as fh:
            df.write_parquet(fh, compression="zstd")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def git_sha(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _write_json_atomic(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _stamp(cfg: Config, sections: Iterable[str] | None) -> dict:
    return {
        "config_hash": cfg.hash(sections),
        "sections": sorted(sections) if sections is not None else "all",
        "git_sha": git_sha(cfg.root),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def begin_stage(
    root: Path,
    stage: str,
    cfg: Config,
    force: bool = False,
    sections: Iterable[str] | None = None,
) -> Path:
    """Prepare a stage directory for a (possibly resumed) run and return it.

    `force` deletes the stage directory first. Otherwise existing chunks are kept only if they were
    started under the same config hash; a different hash raises `StaleStageError`.
    """
    sections = None if sections is None else tuple(sections)
    d = stage_dir(root, stage)
    if force and d.exists():
        shutil.rmtree(d)
    started = _read_json(d / STARTED)
    current = cfg.hash(sections)
    if started is not None:
        if started["config_hash"] != current:
            raise StaleStageError(
                f"{d}: chunks were computed with config {started['config_hash'][:10]}, current "
                f"config is {current[:10]}. Re-run with --force to recompute the stage."
            )
        return d
    _write_json_atomic(d / STARTED, _stamp(cfg, sections))
    return d


def mark_stage_success(
    root: Path, stage: str, rows: int, cfg: Config, sections: Iterable[str] | None = None
) -> Path:
    sections = None if sections is None else tuple(sections)
    path = stage_dir(root, stage) / SUCCESS
    _write_json_atomic(path, {"stage": stage, "rows": int(rows), **_stamp(cfg, sections)})
    return path


def stage_complete(
    root: Path, stage: str, cfg: Config, sections: Iterable[str] | None = None
) -> bool:
    """True iff the stage finished under the current config hash."""
    success = _read_json(stage_dir(root, stage) / SUCCESS)
    return success is not None and success["config_hash"] == cfg.hash(
        None if sections is None else tuple(sections)
    )
