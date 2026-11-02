"""The typical-player ghost (phase 7i, `docs/phase7i_analysis_plan.md` §3).

Gradient-boosted regressors predict a defender's position relative to the ball from the situation:
ball position and velocity, lineup role and position group, phase of play, the three attackers nearest
the ball, and the shape of the defender's team **without them**. Never the defender's own position,
velocity or past. Folds are grouped by player, so a defender's ghost never learned from that defender.
"""

import numpy as np
import polars as pl
from xgboost import XGBRegressor

from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.surrogate.splits import grouped_kfold, leave_one_group_out

CONTEXT_NUMERIC = (
    "ball_x", "ball_y", "ball_vx", "ball_vy", "a1_x", "a1_y", "a2_x", "a2_y", "a3_x", "a3_y", "team_cx", "team_cy",
    "team_depth", "team_width", "team_vx", "team_vy",
)  # fmt: skip
CONTEXT_CATS = ("role", "position_group", "phase_type")
OWN = ("dx", "dy", "x_m", "y_m", "vx", "vy", "speed", "player_id")


def assert_no_own_columns(names) -> None:
    """A ghost that reads the player's own position, velocity or identity would just repeat them."""
    bad = [n for n in names if n in OWN]
    if bad:
        raise ValueError(f"the ghost's inputs hold the defender's own data: {bad}")


def context_row(
    ball: np.ndarray, ball_v: np.ndarray, att: np.ndarray, mates: np.ndarray, mates_v: np.ndarray
) -> list[float]:
    """The numeric inputs for one defender: `att` attackers, `mates` the team without them."""
    d = np.hypot(att[:, 0] - ball[0], att[:, 1] - ball[1])
    near = att[np.argsort(d)[:3]] - ball
    if near.shape[0] < 3:
        near = np.vstack([near, np.full((3 - near.shape[0], 2), np.nan)])
    c = mates.mean(axis=0) - ball
    return [
        ball[0], ball[1], ball_v[0], ball_v[1], *near.ravel().tolist(), c[0], c[1],
        float(mates[:, 0].max() - mates[:, 0].min()), float(mates[:, 1].max() - mates[:, 1].min()),
        float(np.nanmean(mates_v[:, 0])), float(np.nanmean(mates_v[:, 1])),
    ]  # fmt: skip


def design(rows: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = [rows[c].cast(pl.Float32).fill_null(np.nan).to_numpy() for c in CONTEXT_NUMERIC]
    names = list(CONTEXT_NUMERIC)
    for c in CONTEXT_CATS:
        v = rows[c].cast(pl.String).fill_null("none").to_numpy()
        for lev in sorted(set(v)):
            cols.append((v == lev).astype(np.float32))
            names.append(f"{c}={lev}")
    assert_no_own_columns(names)
    return np.column_stack(cols), names


def fit_ghost(rows: pl.DataFrame, cfg, by: str = "player_id") -> pl.DataFrame:
    """Out-of-fold ghost offsets `gx_rel, gy_rel` (relative to the ball), grouped by `by`."""
    g = cfg.space.ghost
    X, _ = design(rows)
    dx, dy = rows["dx"].to_numpy().astype(np.float32), rows["dy"].to_numpy().astype(np.float32)
    groups = rows[by].to_numpy()
    folds = (
        grouped_kfold(groups, int(g["n_splits"]), int(g["seed"]))
        if by == "player_id"
        else leave_one_group_out(groups)
    )
    px, py = np.zeros(rows.height, np.float32), np.zeros(rows.height, np.float32)
    params = {k: g[k] for k in ("max_depth", "n_estimators", "learning_rate")}
    for tr, te in folds:
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), "ghost fit")
        for y, out in ((dx, px), (dy, py)):
            m = XGBRegressor(
                tree_method="hist",
                n_jobs=int(cfg.surrogate.n_threads),
                random_state=int(g["seed"]),
                **params,
            )
            out[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return rows.select("match_id", "frame", "player_id").with_columns(
        pl.Series("gx_rel", px), pl.Series("gy_rel", py)
    )
