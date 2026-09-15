"""Mirror the SkillCorner open data (GitHub + Git LFS + Hugging Face pose) into `raw_root`.

    uv run python -m scripts.fetch_data --config configs/paths.yaml
    uv run python -m scripts.fetch_data --config configs/paths.yaml --match-id 1925299 --no-pose

Idempotent: verified files are skipped; interrupted downloads restart cleanly.
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from bodyshadow.config import load_config
from bodyshadow.io import fetch

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[
        list[int] | None, typer.Option("--match-id", help="Only these matches (repeatable).")
    ] = None,
    tracking: Annotated[bool, typer.Option(help="Include the ~97 MB/match tracking files.")] = True,
    pose: Annotated[bool, typer.Option(help="Include the Hugging Face pose zips.")] = True,
    verify: Annotated[bool, typer.Option(help="Re-hash existing large files.")] = False,
) -> None:
    cfg = load_config(config)
    d = cfg.data
    root: Path = cfg.paths.raw_root
    root.mkdir(parents=True, exist_ok=True)
    wanted = set(match_id) if match_id else None

    files = fetch.select_files(
        fetch.list_repo_data_files(d.repo_tree_api, d.repo_data_prefix), wanted, tracking
    )
    typer.echo(f"{len(files)} repo files to check under {root}")
    records = []
    try:
        for i, (rel, sha) in enumerate(files, 1):
            rec = fetch.fetch_repo_file(
                rel, sha, d.repo_raw_base, d.repo_lfs_base, root, verify_existing=verify
            )
            records.append(rec)
            typer.echo(f"[{i}/{len(files)}] {rec.status:10s} {rec.bytes:>12,d}  {rel}")

        if pose:
            manifest = json.loads((root / d.pose_manifest).read_text(encoding="utf-8"))
            pose_root = root / d.pose_dir
            for rel_in_manifest, entry in manifest["files"].items():
                mid = int(Path(rel_in_manifest).name.split(".")[0])
                if wanted is not None and mid not in wanted:
                    continue
                typer.echo(f"pose {rel_in_manifest} ({int(entry['size_bytes']):,d} bytes) ...")
                rec = fetch.fetch_manifest_file(
                    rel_in_manifest, entry, manifest["base_url"], pose_root, verify_existing=verify
                )
                records.append(rec)
                typer.echo(f"      {rec.status:10s} {rec.bytes:>12,d}  {rec.path}")
    finally:
        log = fetch.write_fetch_log(root, records)
        typer.echo(f"fetch log: {log}")

    total = sum(r.bytes for r in records)
    n_new = sum(r.status == "downloaded" for r in records)
    typer.echo(f"done: {len(records)} files, {n_new} downloaded, {total / 1e9:.2f} GB on disk")


if __name__ == "__main__":
    app()
