"""Assemble outputs/audit/q*.json into docs/data_audit.md, and apply the phase00 §6.3 go/no-go tree.

The go/no-go is computed from the numbers (q10, q11) so it cannot drift from the evidence.
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from scripts.audit._common import Ctx

app = typer.Typer(add_completion=False)

SECTIONS = [
    ("q00", "Inventory & fetch log"),
    ("q01", "Q1 3D pose & coordinate frame"),
    ("q02", "Q2 Ball z"),
    ("q03", "Q3 Tracking vs pose files (rate, overlap, alignment)"),
    ("kloppy_check", "Reader cross-check against kloppy"),
    ("q04", "Q4 Detection & gaps"),
    ("q05", "Q5 Event indexing, sync, normalisation"),
    ("q06", "Q6 Counts"),
    ("q07", "Q7 Physical join level"),
    ("q08", "Q8 Joint error (p90_mae_cm)"),
    ("q09", "Q9 Identity joins"),
    ("q10", "Q10 Pose coverage where it matters (go/no-go)"),
    ("q11", "Q11 z ground datum"),
    ("q12", "Q12 Streaming cost & Parquet conversion"),
]

PROVIDER_STATEMENTS = [
    (
        "data/bodypose/README.md",
        'It is enriching the 2D tracking file with 29 key points, or "joints", per player, positioned on the pitch with 3D coordinates. The file is at 25 FPS, with the standard 2D XY positions interpolated to fit in the same frame rate.',
    ),
    (
        "data/bodypose/README.md",
        "Each key point estimation is associated to a predicted error, in centimeters. This error is defined so that 90% of estimated key points are sitting within this error radius of the joint position, relative to the player's pose.",
    ),
    ("data/bodypose/README.md", "Body Pose is only provided for detected players."),
    (
        "data/bodypose/README.md",
        "Position on the z-axis is accurate relatively to the player's centroid, but not necessarily in the pitch coordinate system.",
    ),
    (
        "data/bodypose/README.md",
        "XY Tracking data and Body Pose are generated separately. This can cause minor misalignments between the XY attributes (positions, is_detected flag) and the Body Pose joints.",
    ),
    (
        "data/bodypose/README.md",
        "across a full match only about a third of player-frames carry joints",
    ),
    (
        "data/bodypose/README.md",
        "The tracking, dynamic events and phases of play files in this repository are at 10 FPS, so frame numbers are not interchangeable: pose_frame = 2.5 * tracking_frame",
    ),
    (
        "README.md (repo)",
        "the unit of the field modelization is the meter, the center of the coordinates is at the center of the pitch. The x axis is the long side and the y axis in the short side.",
    ),
    ("data/phases_of_play (docs)", "Phases of play are only defined when the ball is in play."),
    ("LICENSE (repo)", "MIT License"),
]


MIN_RANKED_DEFENDERS = 20  # phase00 §6.3; the exposure threshold itself comes from q10's evidence


def go_no_go(q: dict) -> tuple[list[str], dict]:
    ev10, ev11 = q["q10"]["evidence"], q["q11"]["evidence"]
    n1, n2, n3 = ev10["N1"], ev10["N2"], ev10["N3"]
    if n3 >= 800:
        pb, k = f"GO as designed (k = 3): N3 = {n3}", 3
    elif n2 >= 800:
        pb, k = f"GO-REDUCED (k = 2): N3 = {n3} < 800, N2 = {n2}", 2
    elif n1 >= 600:
        pb, k = f"GO-REDUCED (slot 1 only): N2 = {n2} < 800, N1 = {n1}", 1
    else:
        pb, k = f"DESCRIPTIVE: N1 = {n1} < 600 — Phase 6 replication REQUIRED", 0
    zone = ev10["shooting_zone"]
    ranked, min_min = zone["defenders_ge_min_usable"], zone["min_exposure_s"] / 60
    so = (
        f"GO (ranked list + sensitivity): {ranked} defenders with >= {min_min:g} min usable shooting-zone exposure"
        if ranked >= MIN_RANKED_DEFENDERS
        else f"DESCRIPTIVE-ONLY: only {ranked} defenders reach {min_min:g} min usable shooting-zone exposure"
    )
    drift = ev11["abs_drift_m"]["p95"]
    ga = f"{'COSMETIC' if drift <= 0.05 else 'REQUIRED'}: slow drift p95 = {drift * 100:.1f} cm"
    replication = "REQUIRED" if k == 0 else "optional"
    lines = [
        f"- **Pass-blocking (4):** {pb}.",
        f"- **Shot occlusion (5):** {so}.",
        f"- **Surrogate (6):** GO — trained on the usable defender-frames of both pose matches; replication on the 18 non-pose matches: {replication}.",
        f"- **Ground anchoring:** {ga}.",
        f"- **Fatigue analysis:** CUT (non-goal; {q['q07']['answer']})",
        "- **Pose is 3D:** " + q["q01"]["answer"],
    ]
    decided = {
        "passblock_k": k,
        "shot_occlusion_ranked": ranked >= MIN_RANKED_DEFENDERS,
        "ground_anchor_required": drift > 0.05,
        "replication_required": k == 0,
    }
    return lines, decided


def _fmt(v, depth=0) -> str:
    return json.dumps(v, indent=1, ensure_ascii=False)


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    ctx = Ctx(config)
    q = {}
    for qid, _ in SECTIONS:
        p = ctx.out_dir / f"{qid}.json"
        if not p.exists():
            raise SystemExit(f"missing {p} — run scripts/audit/{qid}_*.py first")
        q[qid] = json.loads(p.read_text(encoding="utf-8"))
    lines = [
        "# Data audit",
        "",
        "Generated by `scripts/audit/render_report.py` from `outputs/audit/q*.json` — do not edit by hand;",
        "re-run the audit scripts instead. Source data: SkillCorner open data (MIT), A-League 2024/25.",
        "",
        "## Go / no-go",
        "",
    ]
    gng, decided = go_no_go(q)
    lines += gng + ["", "Thresholds: `implementation_plans/phase00_data_audit.md` §6.3.", ""]
    lines += ["## Provider statements (quoted)", ""]
    lines += [f'- *"{text}"* — `{src}`' for src, text in PROVIDER_STATEMENTS]
    lines += [
        "",
        "Competition data rule: only SkillCorner data from this event / prior Cups may be used "
        "(project constraint; quote the official rule text here when available).",
        "",
    ]
    for qid, title in SECTIONS:
        a = q[qid]
        lines += [
            f"## {title}",
            "",
            f"**Question.** {a['question']}",
            "",
            f"**Answer.** {a['answer']}",
            "",
            f"**Implication.** {a['implication']}",
            "",
        ]
        for fig in a.get("figures", []):
            rel = Path(fig).relative_to("docs").as_posix() if fig.startswith("docs/") else fig
            lines += [f"![{title}]({rel})", ""]
        lines += [
            "<details><summary>Evidence</summary>",
            "",
            "```json",
            _fmt(a["evidence"]),
            "```",
            "",
            "</details>",
            "",
        ]
    out = ctx.cfg.root / "docs" / "data_audit.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    (ctx.out_dir / "decisions.json").write_text(json.dumps(decided, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    print("\n".join(gng))


if __name__ == "__main__":
    app()
