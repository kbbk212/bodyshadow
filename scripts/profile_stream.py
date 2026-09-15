"""Memory and reduction profile of a full `iter_by_sequence` pass over one pose match (phase 1).

    uv run python -m scripts.profile_stream --config configs/paths.yaml --match-id 1925299 --force

A no-op stage writes one tiny checkpoint per sequence (`stream_profile`), so a killed run resumes:
the rerun logs `skipped = K` for the K sequences already done. `--crash-after N` hard-exits
(`os._exit`, no cleanup — like a kill) after N newly computed sequences, for the kill test.

Logs to outputs/logs/stream.jsonl: peak RSS (sampled every 100 ms), raw pose rows (Parquet metadata,
no load), yielded joint rows, the reduction ratios, and a hash of the checkpoint contents (identical
for an interrupted+resumed run and an uninterrupted one). Plots RSS over time.
"""

import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import typer  # noqa: E402

from bodyshadow.config import load_config  # noqa: E402
from bodyshadow.io import convert  # noqa: E402
from bodyshadow.io.joints import JOINTS  # noqa: E402
from bodyshadow.io.schemas import BALL_ID  # noqa: E402
from bodyshadow.io.stream import iter_by_sequence  # noqa: E402
from bodyshadow.runtime import checkpoint as ck  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.runtime.memory import rss_mb  # noqa: E402

app = typer.Typer(add_completion=False)
STAGE = "stream_profile"
SECTIONS = ("data", "stream")
SAMPLE_INTERVAL_S = 0.1
CRASH_EXIT_CODE = 3


class RssSampler(threading.Thread):
    def __init__(self, interval_s: float):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.samples: list[tuple[float, float]] = []
        self._halt = threading.Event()
        self._t0 = time.perf_counter()

    def run(self) -> None:
        while not self._halt.is_set():
            self.samples.append((time.perf_counter() - self._t0, rss_mb()))
            self._halt.wait(self.interval_s)

    def stop(self) -> None:
        self._halt.set()
        self.join()


def content_hash(df: pl.DataFrame) -> str:
    h = hashlib.sha1()
    for col in df.sort("sequence_id").iter_columns():
        h.update(col.name.encode())
        h.update(np.ascontiguousarray(col.to_numpy()).tobytes())
    return h.hexdigest()


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[int, typer.Option(help="A pose match.")] = 1925299,
    force: Annotated[bool, typer.Option(help="Discard existing checkpoints first.")] = False,
    limit: Annotated[int | None, typer.Option(help="Stop after N computed sequences.")] = None,
    crash_after: Annotated[
        int | None, typer.Option(help="Hard-exit after N computed sequences.")
    ] = None,
    figure: Annotated[
        Path | None, typer.Option(help="RSS plot (default docs/figures/phase1_memory.png).")
    ] = None,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ck.begin_stage(root, STAGE, cfg, force=force, sections=SECTIONS)
    figure = figure or cfg.root / "docs" / "figures" / "phase1_memory.png"

    sampler = RssSampler(SAMPLE_INTERVAL_S)
    sampler.start()
    t0 = time.perf_counter()
    skipped = computed = 0

    def skip(mid: int, sid: int) -> bool:
        nonlocal skipped
        done = ck.chunk_done(ck.chunk_path(root, STAGE, mid, sid))
        skipped += done
        return done

    log_stage(log_dir, "stream", "start", match_id=match_id, force=force)
    for sf in iter_by_sequence(cfg, match_id, skip=skip):
        joint_rows = int(np.isfinite(sf.pose[..., 0]).sum())
        chunk = pl.DataFrame(
            {
                "match_id": [match_id],
                "sequence_id": [sf.sequence_id],
                "n_frames": [sf.frames.size],
                "n_players": [sf.player_ids.size],
                "joint_rows": [joint_rows],
            },
            schema={c: pl.Int32 for c in ("match_id", "sequence_id", "n_frames", "n_players")}
            | {"joint_rows": pl.Int64},
        )
        ck.write_chunk(chunk, ck.chunk_path(root, STAGE, match_id, sf.sequence_id))
        computed += 1
        if crash_after is not None and computed >= crash_after:
            log_stage(
                log_dir, "stream", "crash", match_id=match_id, computed=computed, skipped=skipped
            )
            os._exit(CRASH_EXIT_CODE)
        if limit is not None and computed >= limit:
            break
    seconds = time.perf_counter() - t0
    sampler.stop()

    done = convert.scan(root, STAGE, [match_id]).collect()
    raw_pose_rows = pq.ParquetFile(
        convert.table_path(cfg.paths.parquet_root, "pose", match_id)
    ).metadata.num_rows
    player_frames = (
        convert.scan(cfg.paths.parquet_root, "pose_tracking", [match_id])
        .filter(pl.col("player_id") != BALL_ID)
        .select(pl.len())
        .collect()
        .item()
    )
    yielded = int(done["joint_rows"].sum())
    ratio_all = player_frames * len(JOINTS) / max(yielded, 1)
    n_sequences = convert.scan(root, "sequences", [match_id]).select(pl.len()).collect().item()
    complete = done.height == n_sequences
    record = log_stage(
        log_dir, "stream", "profile",
        match_id=match_id, sequences=n_sequences, chunks_done=done.height, complete=complete,
        skipped=skipped, computed=computed, seconds=round(seconds, 1),
        peak_rss_mb=round(max(r for _, r in sampler.samples), 1),
        raw_pose_rows=raw_pose_rows, yielded_joint_rows=yielded,
        reduction_ratio=round(raw_pose_rows / max(yielded, 1), 1),
        reduction_ratio_vs_all_player_frames=round(ratio_all, 1),
        output_hash=content_hash(done),
    )  # fmt: skip
    if complete:
        ck.mark_stage_success(root, STAGE, done.height, cfg, sections=SECTIONS)

    t, r = zip(*sampler.samples, strict=True)
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=int(cfg.figures.dpi) // 2)
    ax.plot(t, r, color="#2a6f97", linewidth=1)
    budget_mb = float(cfg.runtime.peak_rss_budget_gb) * 1024
    ax.axhline(budget_mb, color="#c0392b", linestyle="--", linewidth=1)
    ax.set_xlabel("seconds")
    ax.set_ylabel("RSS (MB)")
    ax.set_title(
        f"iter_by_sequence, match {match_id}: {computed} sequences computed, {skipped} skipped; "
        f"peak {record['peak_rss_mb']:.0f} MB (budget dashed)",
        fontsize=9,
    )
    fig.tight_layout()
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure)
    plt.close(fig)


if __name__ == "__main__":
    app()
