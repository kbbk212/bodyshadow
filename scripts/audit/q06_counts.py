"""Q6 — Totals: passes (outcome labels verbatim), shots, high_pass labels, restarts, in-play frames.

Must reproduce the counts in implementation_plans/00_data_source.md §3.
"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, run, write_answer

app = typer.Typer(add_completion=False)
EXPECTED = {"all": {"passes": 16334, "unsuccessful": 2786, "shots": 499},
            "pose": {"passes": 1841, "unsuccessful": 313, "shots": 51}}  # fmt: skip
RESTART_WORDS = ("free_kick", "corner", "throw_in", "goal_kick")


def is_restart() -> pl.Expr:
    st = pl.col("start_type").cast(pl.String).fill_null("")
    return pl.col("game_interruption_before").is_not_null() | pl.any_horizontal(
        [st.str.contains(w) for w in RESTART_WORDS]
    )


def summarise(ev: pl.DataFrame, ph: pl.DataFrame) -> dict:
    pos = ev.filter(pl.col("event_type") == "player_possession")
    passes = pos.filter(pl.col("end_type") == "pass")
    return {
        "matches": ev["match_id"].n_unique(),
        "passes": passes.height,
        "pass_outcome": dict(passes.group_by("pass_outcome").len().iter_rows()),
        "unsuccessful": passes.filter(pl.col("pass_outcome") == "unsuccessful").height,
        "high_pass": {str(k): v for k, v in passes.group_by("high_pass").len().iter_rows()},
        "passes_from_restarts": passes.filter(is_restart()).height,
        "passes_fully_extrapolated": passes.filter(
            pl.col("fully_extrapolated").fill_null(False)
        ).height,
        "passes_no_receiver": passes.filter(pl.col("player_targeted_id").is_null()).height,
        "shots": pos.filter(pl.col("end_type") == "shot").height,
        "end_types": dict(pos.group_by("end_type").len().iter_rows()),
        "event_types": dict(ev.group_by("event_type").len().iter_rows()),
        "in_play_frames_10fps": int((ph["frame_end"] - ph["frame_start"] + 1).sum()),
        "in_play_minutes_per_match": float(
            (ph["frame_end"] - ph["frame_start"] + 1).sum() / 600 / ph["match_id"].n_unique()
        ),
        "phases": ph.height,
    }


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        ev = ctx.scan("events").collect()
        ph = ctx.scan("phases").collect()
        if ev.height == 0:
            raise AuditIncomplete("no converted events")
        s_all = summarise(ev, ph)
        s_pose = summarise(
            ev.filter(pl.col("match_id").is_in(ctx.pose_ids)),
            ph.filter(pl.col("match_id").is_in(ctx.pose_ids)),
        )
        mismatch = {
            scope: {k: (got[k], v) for k, v in EXPECTED[scope].items() if got[k] != v}
            for scope, got in (("all", s_all), ("pose", s_pose))
        }
        mismatch = {k: v for k, v in mismatch.items() if v}
        write_answer(
            AuditAnswer(
                question="Total shot count. Total pass count. Total defensive-phase frames.",
                answer=(
                    f"All {s_all['matches']} matches: {s_all['passes']:,} passes ({s_all['unsuccessful']:,} unsuccessful), "
                    f"{s_all['shots']} shots, {s_all['in_play_frames_10fps']:,} in-play frames "
                    f"(~{s_all['in_play_minutes_per_match']:.0f} min/match, each one team's defensive phase). "
                    f"Pose matches: {s_pose['passes']:,} passes, {s_pose['shots']} shots. "
                    + (
                        "Reproduces 00_data_source §3."
                        if not mismatch
                        else f"MISMATCH vs 00_data_source: {mismatch}"
                    )
                ),
                evidence={
                    "all_matches": s_all,
                    "pose_matches": s_pose,
                    "mismatch_vs_plan": mismatch,
                    "restart_rule": "game_interruption_before not null OR start_type mentions "
                    + "/".join(RESTART_WORDS),
                },
                implication=(
                    f"Pose matches: {s_pose['passes_from_restarts']} passes follow restarts and "
                    f"{s_pose['passes_fully_extrapolated']} are fully extrapolated — both dropped in 4a. "
                    "Defensive-phase frames = in-play frames (phases exist only in play)."
                ),
            ),
            ctx.out_dir,
            "q06",
        )

    run(go)


if __name__ == "__main__":
    app()
