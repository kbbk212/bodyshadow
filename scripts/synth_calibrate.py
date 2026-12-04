"""Phase 8a: measure the real tables' structure once, for the synthetic generator.

    uv run python -m scripts.synth_calibrate --config configs/paths.yaml

Reads the saved player-match tables of 7e, 7f, 7g and 7i (counts only, no values) and prints the constants that go
into `configs/synth.yaml` under `units`: matches per team, position shares, exposure per player-match, and how many
matches a player appears in. The generator itself never reads real data.
"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import load_config
from bodyshadow.io.convert import scan

app = typer.Typer(add_completion=False)
STUDIES = ("7e", "7f", "7g", "7i")


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    meta = scan(cfg.paths.parquet_root, "match_meta").collect()
    teams = pl.concat(
        [
            meta.select(pl.col("home_team_id").alias("t")),
            meta.select(pl.col("away_team_id").alias("t")),
        ]
    )
    per_team = sorted(teams.group_by("t").len()["len"].to_list(), reverse=True)
    pm = pl.concat([pl.read_parquet(cfg.paths.outputs_root / f"phase{s}" / "player_matches.parquet").select("match_id", "player_id", "team_id", pl.col("position_group").cast(pl.String), "n") for s in STUDIES])  # fmt: skip
    pm = pm.filter(pl.col("n") > 0)
    per_player = pl.concat([pl.read_parquet(cfg.paths.outputs_root / f"phase{s}" / "player_matches.parquet").group_by("player_id").len() for s in STUDIES])["len"]  # fmt: skip
    shares = pm.group_by("position_group").len().with_columns(pl.col("len") / pl.col("len").sum())
    per_team_match = pl.concat([pl.read_parquet(cfg.paths.outputs_root / f"phase{s}" / "player_matches.parquet").group_by("match_id", "team_id").len() for s in STUDIES])["len"]  # fmt: skip
    players_per_team = pl.read_parquet(cfg.paths.outputs_root / "phase7f" / "player_matches.parquet").group_by("team_id").agg(pl.col("player_id").n_unique())["player_id"]  # fmt: skip
    w = np.log(pm["n"].to_numpy().astype(float))
    out = {
        "team_matches": per_team,
        "position_shares": {g: round(float(s), 3) for g, s in sorted(shares.iter_rows())},
        "starters": int(per_team_match.median()),
        "squad": int(round(float(players_per_team.median()))),
        "weight_median_by_study": {
            s: float(
                pl.read_parquet(cfg.paths.outputs_root / f"phase{s}" / "player_matches.parquet")[
                    "n"
                ].median()
            )
            for s in STUDIES
        },  # fmt: skip
        "weight_log_sd": round(
            float(
                np.mean(
                    [
                        np.log(
                            pl.read_parquet(
                                cfg.paths.outputs_root / f"phase{s}" / "player_matches.parquet"
                            )["n"]
                            .to_numpy()
                            .astype(float)
                        ).std()
                        for s in STUDIES
                    ]
                )
            ),
            2,
        ),  # fmt: skip
        "matches_per_player": {"median": float(per_player.median()), "max": int(per_player.max())},
        "pooled_log_weight_sd": round(float(w.std()), 2),
    }
    typer.echo(json.dumps(out, indent=1))


if __name__ == "__main__":
    app()
