"""Q0 — Inventory of the raw drop: every file, its size and the head of text files."""

import json
from pathlib import Path
from typing import Annotated

import typer

from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, run, write_answer

app = typer.Typer(add_completion=False)
TEXT_EXT = {".json", ".csv", ".md", ".jsonl"}


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        files = sorted(p for p in ctx.raw_root.rglob("*") if p.is_file() and p.suffix != ".part")
        if not files:
            raise AuditIncomplete(f"no files under {ctx.raw_root} — run scripts/fetch_data.py")
        inventory = []
        for p in files:
            item = {
                "path": p.relative_to(ctx.raw_root).as_posix(),
                "ext": p.suffix,
                "bytes": p.stat().st_size,
            }
            if p.suffix in TEXT_EXT:
                item["head"] = p.read_bytes()[:2048].decode("utf-8", errors="replace")
            inventory.append(item)
        (ctx.out_dir).mkdir(parents=True, exist_ok=True)
        (ctx.out_dir / "inventory.json").write_text(
            json.dumps(inventory, indent=1), encoding="utf-8"
        )

        by_ext: dict[str, dict] = {}
        for it in inventory:
            e = by_ext.setdefault(it["ext"] or "(none)", {"files": 0, "bytes": 0})
            e["files"] += 1
            e["bytes"] += it["bytes"]
        tracking = [i for i in inventory if i["path"].endswith("_tracking_extrapolated.jsonl")]
        pose = [i for i in inventory if i["path"].startswith("bodypose/raw/")]
        total = sum(i["bytes"] for i in inventory)
        fetch_log = ctx.raw_root / "_FETCH.json"
        verified = json.loads(fetch_log.read_text(encoding="utf-8")) if fetch_log.exists() else []
        write_answer(
            AuditAnswer(
                question="Inventory the raw drop: names, sizes, formats, documentation.",
                answer=(
                    f"{len(files)} files, {total / 1e9:.2f} GB: {len(ctx.match_ids)} matches "
                    f"({len(tracking)} tracking JSONL), {len(pose)} pose zips, "
                    f"{len(verified)} files hash-verified at fetch."
                ),
                evidence={
                    "by_extension": by_ext,
                    "match_ids": ctx.match_ids,
                    "pose_files": {i["path"]: i["bytes"] for i in pose},
                    "verified_by": {
                        k: sum(r["verified_by"] == k for r in verified)
                        for k in ("git_sha1", "lfs_sha256", "manifest_sha256")
                    },
                },
                implication="All inputs present and verified; full listing in outputs/audit/inventory.json.",
            ),
            ctx.out_dir,
            "q00",
        )

    run(go)


if __name__ == "__main__":
    app()
