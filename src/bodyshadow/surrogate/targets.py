"""Targets onto the 2D features, and the 2 Hz training sample (phase 6a step C).

Targets exist only for the pose matches and come from the pose-derived tables:

- `omega`, `projected_width_m` from `occlusion` (3c) — the two the high-level plan names;
- `dV` from `delta_v` (5b) — so the surrogate can give league-wide xGPpos; defined only in
  shooting-zone frames (`in_delta_v`), null on contact frames;
- `facing_rel_cos`, `facing_rel_sin` — the body facing from `occlusion`, re-expressed relative to
  the defender->ball direction **of the tracked positions** (the same direction the optional 6b §H
  replication will rotate the canonical body by), for that replication only.

A feature row joins a target row on `(match_id, frame, player_id)`. Feature rows come from the
tracking file and target rows from the pose file, whose positions differ (Phase 0 O3: 0.27 m median,
2.3 m p95), so the two defender sets differ at the radius edge; both one-sided counts are reported.
Rows whose body was unusable (`omega` null) are dropped and counted.
"""

import numpy as np
import polars as pl

KEYS = ["match_id", "frame", "player_id"]
TARGET_COLS = ("omega", "projected_width_m", "dV", "facing_rel_cos", "facing_rel_sin")


def relative_facing(rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Body facing (`facing_cos/sin`) relative to the tracked defender->ball direction.

    `rows` carries `facing_cos, facing_sin, x_m, y_m, ball_x_m, ball_y_m` in one (normalised) frame;
    the facing is rotated by minus the defender->ball angle. NaN where any input is missing.
    """
    ux, uy = (
        (rows["ball_x_m"] - rows["x_m"]).cast(pl.Float32).fill_null(np.nan).to_numpy(),
        (rows["ball_y_m"] - rows["y_m"]).cast(pl.Float32).fill_null(np.nan).to_numpy(),
    )
    n = np.hypot(ux, uy)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = np.where(n > 0, ux / n, np.nan), np.where(n > 0, uy / n, np.nan)
    fc = rows["facing_cos"].cast(pl.Float32).fill_null(np.nan).to_numpy()
    fs = rows["facing_sin"].cast(pl.Float32).fill_null(np.nan).to_numpy()
    return (fc * ux + fs * uy).astype(np.float32), (fs * ux - fc * uy).astype(np.float32)


def attach_targets(
    feats: pl.LazyFrame, occlusion: pl.LazyFrame, delta_v: pl.LazyFrame
) -> tuple[pl.DataFrame, dict]:
    """`(training rows, counts)`: features with every target, usable-body rows only."""
    occ = occlusion.select(
        *KEYS, "omega", "projected_width_m", "facing_cos", "facing_sin",
        pl.col("culled").alias("target_culled"),
    )  # fmt: skip
    dv = delta_v.select(*KEYS, "dV", pl.lit(True).alias("in_delta_v"))
    joined = (
        feats.join(occ, on=KEYS, how="inner")
        .join(dv, on=KEYS, how="left")
        .with_columns(pl.col("in_delta_v").fill_null(False))
        .collect()
    )
    n_feat = feats.select(pl.len()).collect().item()
    n_occ = occlusion.select(pl.len()).collect().item()
    usable = joined.filter(pl.col("omega").is_not_null())

    rel_cos, rel_sin = relative_facing(usable)
    out = usable.drop("facing_cos", "facing_sin").with_columns(
        pl.Series("facing_rel_cos", rel_cos).fill_nan(None),
        pl.Series("facing_rel_sin", rel_sin).fill_nan(None),
    )
    counts = {
        "feature_rows": n_feat,
        "target_rows": n_occ,
        "joined": joined.height,
        "features_without_target": n_feat - joined.height,
        "targets_without_features": n_occ - joined.height,
        "dropped_unusable_body": joined.height - usable.height,
        "usable": out.height,
        "in_delta_v": int(out["in_delta_v"].sum()),
        "dV_null_contact": int((out["in_delta_v"] & out["dV"].is_null()).sum()),
    }
    return out, counts


def select_2hz(df: pl.LazyFrame | pl.DataFrame, hz: float, by=("match_id", "player_id")):
    """Per `by`, the row nearest each `1/hz` tick of `t_s` (ties to the earlier row).

    Rate-agnostic: written in seconds, so 10 fps sources with 5 Hz targets and 25 fps sources pick
    the right rows alike. Each row can only serve its own nearest tick, so a gap in a player's
    frames leaves that tick empty instead of borrowing a far-away row. A decorrelation device for
    training only: the application predicts every 5 Hz frame.
    """
    tick = (pl.col("t_s").cast(pl.Float64) * hz).round()
    dist = ((pl.col("t_s").cast(pl.Float64) - tick / hz).abs() * 1e6).round()  # microseconds
    return (
        df.with_columns(tick.cast(pl.Int64).alias("_tick"), dist.alias("_dist"))
        .sort(*by, "_tick", "_dist", "t_s")
        .unique([*by, "_tick"], keep="first", maintain_order=True)
        .drop("_tick", "_dist")
    )
