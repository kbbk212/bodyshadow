"""Q7 — Is the physical dataset joinable at match level, or only season level?"""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, run, write_answer

app = typer.Typer(add_completion=False)
MATCH_KEYS = ("match_id", "game_id", "match", "fixture_id")


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        files = sorted((ctx.raw_root / "aggregates").glob("*.csv"))
        if not files:
            raise AuditIncomplete("no aggregates/*.csv")
        info = {}
        for f in files:
            df = pl.read_csv(f, infer_schema_length=0, n_rows=5000)
            cols = df.columns
            keys = [c for c in cols if c.lower() in MATCH_KEYS]
            info[f.name] = {
                "rows_read": df.height,
                "n_columns": len(cols),
                "match_key_columns": keys,
                "id_like_columns": [c for c in cols if c.lower().endswith("_id")][:15],
                "season_like_columns": [
                    c
                    for c in cols
                    if any(
                        w in c.lower() for w in ("season", "competition", "count_match", "matches")
                    )
                ][:10],
                "first_columns": cols[:12],
            }
        joinable = any(v["match_key_columns"] for v in info.values())
        write_answer(
            AuditAnswer(
                question="Is the physical dataset joinable at match level to tracking matches, or only season level?",
                answer=(
                    "Match-level key found: "
                    + str(
                        {
                            k: v["match_key_columns"]
                            for k, v in info.items()
                            if v["match_key_columns"]
                        }
                    )
                    if joinable
                    else f"Season level only: none of {len(files)} aggregate files has a match key ({', '.join(MATCH_KEYS)})."
                ),
                evidence=info,
                implication=(
                    "Fatigue analysis stays CUT (non-goal)."
                    if not joinable
                    else "A match-level join exists — fatigue analysis could be revisited, but it remains a non-goal."
                ),
            ),
            ctx.out_dir,
            "q07",
        )

    run(go)


if __name__ == "__main__":
    app()
