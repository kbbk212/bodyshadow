"""Raw SkillCorner files → validated, partitioned Parquet.

    uv run python -m scripts.convert_match --config configs/paths.yaml --match-id 1925299
    uv run python -m scripts.convert_match --config configs/paths.yaml            # all matches

Skips matches already converted unless --force. Logs sizes, rows and timings to
outputs/logs/convert.jsonl.
"""

import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.config import load_config
from bodyshadow.io import convert, raw
from bodyshadow.runtime.logging import log_stage

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    pose: Annotated[bool, typer.Option(help="Also convert pose zips where present.")] = True,
    force: Annotated[bool, typer.Option(help="Re-convert even if outputs exist.")] = False,
    limit: Annotated[int | None, typer.Option(help="Convert at most N matches.")] = None,
) -> None:
    cfg = load_config(config)
    log_dir = cfg.paths.outputs_root / "logs"
    ids = list(match_id) if match_id else raw.list_match_ids(cfg.paths.raw_root)
    if limit:
        ids = ids[:limit]
    for mid in ids:
        if not force and convert.is_converted(cfg, mid, pose):
            log_stage(log_dir, "convert", "skip", match_id=mid)
            continue
        log_stage(log_dir, "convert", "start", match_id=mid)
        rep = convert.convert_match(cfg, mid, include_pose=pose, skip_existing=not force)
        log_stage(log_dir, "convert", "done", **rep.to_dict())
        if "pose" in rep.rows:
            t0 = time.perf_counter()
            lf = convert.scan(cfg.paths.parquet_root, "pose", [mid])
            first = lf.select(pl.col("pose_frame").min()).collect().item()
            n = lf.filter(pl.col("pose_frame").is_between(first, first + 125)).collect().height
            log_stage(
                log_dir, "convert", "load_probe", match_id=mid, rows=n,
                seconds=round(time.perf_counter() - t0, 3),
                what="scan_parquet(pose).filter(5 s of frames).collect()",
            )  # fmt: skip


if __name__ == "__main__":
    app()
