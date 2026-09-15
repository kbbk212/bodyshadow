"""Structured stage logging: one JSON line per event, with memory at every boundary.

These logs are the evidence for the memory and reduction criteria; they go to
`outputs/logs/{stage}.jsonl` (the `runtime.log_dir` config key).
"""

import json
import time
from pathlib import Path

from bodyshadow.runtime.memory import available_gb, rss_mb

_T0 = time.perf_counter()


def log_stage(log_dir: Path, stage: str, event: str, echo: bool = True, **fields) -> dict:
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stage": stage,
        "event": event,
        "rss_mb": round(rss_mb(), 1),
        "avail_mb": round(available_gb() * 1024, 1),
        "elapsed_s": round(time.perf_counter() - _T0, 2),
        **fields,
    }
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{stage}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    if echo:
        extras = " ".join(f"{k}={v}" for k, v in fields.items())
        print(f"[{stage}] {event} rss={record['rss_mb']}MB {extras}", flush=True)
    return record
