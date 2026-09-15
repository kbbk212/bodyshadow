"""Q12 — Streaming cost: JSON parse rate for a pose match, full conversion time, peak RSS,
Parquet sizes, and the lazy-scan load time (from outputs/logs/convert.jsonl)."""

import importlib.util
import itertools
import json
import time
import zipfile
from pathlib import Path
from typing import Annotated

import typer

from bodyshadow.io import raw
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, run, write_answer

app = typer.Typer(add_completion=False)
N_LINES = 7500  # 5 min of 25 fps pose


def _parse_rate(zip_path: Path, loads) -> dict:
    with zipfile.ZipFile(zip_path) as zf:
        name = next(
            n for n in zf.namelist() if n.endswith(".jsonl") and not n.startswith("__MACOSX/")
        )
        total_lines_est = None
        with zf.open(name) as fh:
            t0 = time.perf_counter()
            nbytes = 0
            for line in itertools.islice(fh, N_LINES):
                nbytes += len(line)
                loads(line)
            dt = time.perf_counter() - t0
        size = zf.getinfo(name).file_size
        total_lines_est = size / (nbytes / N_LINES)
    return {
        "lines": N_LINES,
        "seconds": dt,
        "mb_per_s": nbytes / 1e6 / dt,
        "est_full_match_parse_s": dt * total_lines_est / N_LINES,
        "uncompressed_gb": size / 1e9,
    }


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        files = raw.match_files(ctx.raw_root, ctx.pose_ids[0], ctx.cfg.data.pose_dir)
        if files.pose_zip is None:
            raise AuditIncomplete("pose zip missing")
        rates = {"stdlib_json": _parse_rate(files.pose_zip, json.loads)}
        if importlib.util.find_spec("orjson"):
            import orjson

            rates["orjson"] = _parse_rate(files.pose_zip, orjson.loads)
        log = ctx.cfg.paths.outputs_root / "logs" / "convert.jsonl"
        conv, probes = {}, {}
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["event"] == "done" and "pose" in r.get("seconds", {}):
                    conv[r["match_id"]] = {
                        "pose_seconds": r["seconds"]["pose"],
                        "tracking_seconds": r["seconds"]["tracking"],
                        "rss_mb_at_end": r["rss_mb"],
                        "rows": r["rows"],
                        "parquet_mb": {k: round(v / 1e6, 1) for k, v in r["parquet_bytes"].items()},
                        "raw_mb": {k: round(v / 1e6, 1) for k, v in r["raw_bytes"].items()},
                    }
                if r["event"] == "load_probe":
                    probes[r["match_id"]] = {"rows": r["rows"], "seconds": r["seconds"]}
        if not conv:
            raise AuditIncomplete("no pose conversion recorded in outputs/logs/convert.jsonl")
        m0 = conv[min(conv)]
        write_answer(
            AuditAnswer(
                question="Streaming throughput: time to parse one pose match on the laptop; Parquet size (O9).",
                answer=(
                    f"stdlib json parses {rates['stdlib_json']['mb_per_s']:.0f} MB/s (~{rates['stdlib_json']['est_full_match_parse_s'] / 60:.1f} min "
                    f"per {rates['stdlib_json']['uncompressed_gb']:.1f} GB match); full pose conversion {m0['pose_seconds'] / 60:.1f} min, "
                    f"pose Parquet {m0['parquet_mb'].get('pose', 0):.0f} MB for {m0['rows'].get('pose', 0) / 1e6:.1f} M joint rows."
                ),
                evidence={"parse_rates": rates, "conversion": conv, "load_probes": probes},
                implication=(
                    "Conversion is a one-off (minutes per match); everything downstream reads Parquet, so "
                    "orjson is not needed unless conversion is re-run often."
                ),
            ),
            ctx.out_dir,
            "q12",
        )

    run(go)


if __name__ == "__main__":
    app()
