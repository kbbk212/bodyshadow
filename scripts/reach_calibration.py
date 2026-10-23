"""Effective reach from the pose matches (phase 7f, step 1.3 of the pre-registration).

    uv run python -m scripts.reach_calibration --config configs/paths.yaml

Per pose match: `pose_clean` foot joints vs `midHip` on usable defender-frames near the ball
(`pose/reach.py`). Writes `outputs/phase7f/reach.json` (population reach = the `reach_m` the 2D
model uses, per-player reach, spread, correlation with the estimated height).
"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from scipy.stats import spearmanr

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.pose import reach

app = typer.Typer(add_completion=False)


def reach_path(cfg: Config) -> Path:
    return cfg.paths.outputs_root / "phase7f" / "reach.json"


def calibrate(cfg: Config) -> dict:
    ic = cfg.engage.intercept
    root = cfg.paths.derived_root
    per, heights, n_samples = [], [], 0
    for mid in cfg.data.pose_match_ids:
        pose = (
            scan(root, "pose_clean", [mid])
            .select("frame", "player_id", "kp", "x_cm", "y_cm")
            .collect()
        )
        cov = (
            scan(root, "pose_coverage", [mid])
            .select("frame", "player_id", "usable", "dist_ball_m")
            .collect()
        )
        s = reach.reach_samples(pose, cov, float(ic.reach_ball_dist_m))
        n_samples += s.height
        per.append(
            reach.effective_reach(
                s, float(ic.reach_quantile), int(ic.reach_min_frames)
            ).with_columns(pl.lit(int(mid), pl.Int32).alias("match_id"))
        )
        heights.append(
            scan(root, "player_bone_medians", [mid])
            .select("player_id", "height_est_m")
            .collect()
            .group_by("player_id")
            .agg(pl.col("height_est_m").drop_nulls().first())
        )
        del pose, cov
    players = pl.concat(per).join(pl.concat(heights), on="player_id", how="left")
    pop = reach.population_reach(players)
    h = players.drop_nulls("height_est_m")
    rho = (
        float(spearmanr(h["reach_m"], h["height_est_m"]).statistic)
        if h.height > 3
        else float("nan")
    )
    r = players["reach_m"].to_numpy()
    return {
        "population_reach_m": pop,
        "players": players.height,
        "samples": n_samples,
        "p10_m": float(np.percentile(r, 10)),
        "p90_m": float(np.percentile(r, 90)),
        "spearman_height": rho,
        "per_player": players.select(
            "match_id", "player_id", "frames", "reach_m", "height_est_m"
        ).to_dicts(),
    }


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    out = calibrate(cfg)
    path = reach_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "per_player"})


if __name__ == "__main__":
    app()
