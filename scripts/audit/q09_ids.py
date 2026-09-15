"""Q9 — Do player ids agree across tracking, pose, events and match.json?"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from bodyshadow.io.schemas import BALL_ID
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, run, write_answer

app = typer.Typer(add_completion=False)


def _ids(lf: pl.LazyFrame, col: str) -> set[int]:
    return set(lf.select(pl.col(col).drop_nulls().unique()).collect()[col].to_list())


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        rows, gk = [], {}
        for mid in ctx.match_ids:
            players = ctx.scan("players", [mid]).collect()
            if players.height == 0:
                raise AuditIncomplete(f"players missing for {mid}")
            ids, objs = (
                set(players["player_id"].to_list()),
                set(players["trackable_object"].to_list()),
            )
            sources = {
                "tracking": _ids(ctx.scan("tracking", [mid]), "player_id"),
                "events.player_id": _ids(ctx.scan("events", [mid]), "player_id"),
                "events.player_targeted_id": _ids(ctx.scan("events", [mid]), "player_targeted_id"),
            }
            if mid in ctx.pose_ids:
                sources["pose"] = _ids(ctx.scan("pose", [mid]), "player_id")
                sources["pose_tracking"] = _ids(ctx.scan("pose_tracking", [mid]), "player_id") - {
                    BALL_ID
                }
            for src, s in sources.items():
                rows.append({
                    "match_id": mid, "source": src, "n_ids": len(s),
                    "unmatched_vs_id": len(s - ids), "unmatched_vs_trackable_object": len(s - objs),
                })  # fmt: skip
            gk[mid] = players.filter(pl.col("is_gk")).height
        tab = pl.DataFrame(rows)
        tot = tab.group_by("source").agg(
            pl.col("n_ids").sum(),
            pl.col("unmatched_vs_id").sum(),
            pl.col("unmatched_vs_trackable_object").sum(),
        )
        n_unmatched = int(tab["unmatched_vs_id"].sum())
        n_via_obj = int(
            tab.filter(pl.col("unmatched_vs_trackable_object") < pl.col("n_ids"))["n_ids"].sum()
        )
        spatial_ok = (
            int(
                tab.filter(pl.col("source").is_in(["tracking", "pose", "pose_tracking"]))[
                    "unmatched_vs_id"
                ].sum()
            )
            == 0
        )
        stray = (
            tab.filter(pl.col("unmatched_vs_id") > 0)
            .select("match_id", "source", "unmatched_vs_id")
            .to_dicts()
        )
        write_answer(
            AuditAnswer(
                question="Do player ids agree across tracking, pose, events and match metadata (id vs trackable_object)?",
                answer=(
                    (
                        "Yes: every tracking and pose id is a match.json players[].id"
                        if spatial_ok
                        else "NO: tracking/pose ids unmatched"
                    )
                    + f" (trackable_object matches {'none' if n_via_obj == 0 else n_via_obj}); "
                    + (
                        f"{n_unmatched} event id(s) not in the lineup: {stray}. "
                        if n_unmatched
                        else "events agree too. "
                    )
                    + f"Goalkeepers per match via player_role: {sorted(set(gk.values()))}."
                ),
                evidence={
                    "per_source_totals": tot.to_dicts(),
                    "per_match": tab.to_dicts(),
                    "goalkeepers_per_match": gk,
                    "stray_event_ids": stray,
                },
                implication=(
                    "data.player_id_field = id; joins need no id map. Event rows whose player is not in the "
                    "lineup are dropped and counted where they occur."
                    if spatial_ok
                    else "Build an explicit id map from match.json before any join."
                ),
            ),
            ctx.out_dir,
            "q09",
        )

    run(go)


if __name__ == "__main__":
    app()
