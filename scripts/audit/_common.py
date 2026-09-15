"""Shared audit plumbing: the answer contract, output locations, small stats helpers."""

import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from bodyshadow.config import Config, load_config
from bodyshadow.io import convert, raw


@dataclass
class AuditAnswer:
    question: str  # verbatim from the high-level plan / O-number from 00_data_source
    answer: str  # one line: a number or a quote
    evidence: dict = field(default_factory=dict)  # counts, quantiles, quoted field names
    figures: list[str] = field(default_factory=list)  # paths under docs/figures/audit/
    implication: str = ""  # what this changes downstream


class AuditIncomplete(RuntimeError):
    """The question could not be answered — the script must exit non-zero."""


def write_answer(a: AuditAnswer, out_dir: Path, qid: str) -> Path:
    if not a.answer or not a.answer.strip():
        raise AuditIncomplete(f"{qid}: empty answer")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{qid}.json"
    path.write_text(json.dumps(_jsonable(asdict(a)), indent=1), encoding="utf-8")
    print(f"[{qid}] {a.answer}")
    return path


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating | float):
        f = float(o)
        return None if math.isnan(f) else round(f, 5)
    if isinstance(o, Path):
        return o.as_posix()
    return o


class Ctx:
    """Resolved config + paths every audit script needs."""

    def __init__(self, config: Path):
        self.cfg: Config = load_config(config)
        self.raw_root: Path = self.cfg.paths.raw_root
        self.pq: Path = self.cfg.paths.parquet_root
        self.out_dir: Path = self.cfg.paths.outputs_root / "audit"
        self.fig_dir: Path = self.cfg.root / "docs" / "figures" / "audit"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.match_ids = raw.list_match_ids(self.raw_root)
        self.pose_ids = [int(m) for m in self.cfg.data.pose_match_ids]

    def scan(self, table: str, match_ids: list[int] | None = None) -> pl.LazyFrame:
        return convert.scan(self.pq, table, match_ids)

    def rel(self, path: Path) -> str:
        return path.relative_to(self.cfg.root).as_posix()


def quantiles(s: pl.Series | np.ndarray, qs=(0.05, 0.5, 0.95)) -> dict[str, float]:
    arr = s.drop_nulls().to_numpy() if isinstance(s, pl.Series) else np.asarray(s)
    arr = arr[~np.isnan(arr.astype(float))]
    if arr.size == 0:
        return {f"p{int(q * 100)}": float("nan") for q in qs}
    return {f"p{int(q * 100)}": float(np.quantile(arr, q)) for q in qs}


def run(fn) -> None:
    """Call an audit function; any AuditIncomplete or exception exits non-zero."""
    try:
        fn()
    except AuditIncomplete as exc:
        print(f"AUDIT INCOMPLETE: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
