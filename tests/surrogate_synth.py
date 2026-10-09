"""A synthetic surrogate training table: every registry feature, two matches (phase 6b tests)."""

import numpy as np
import polars as pl

from bodyshadow.surrogate.features import FEATURES


def make_table(n_per_match: int = 1500, seed: int = 0) -> pl.DataFrame:
    """A training-table look-alike: every registry feature, two matches, 10 players each."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_match
    cols: dict[str, np.ndarray] = {}
    for name, spec in FEATURES.items():
        if spec.kind == "num":
            cols[name] = rng.uniform(0, 10, n).astype(np.float32)
        elif spec.kind == "bool":
            cols[name] = rng.random(n) < 0.5
        else:
            cols[name] = rng.choice(["a", "b", "c"], n)
    cols["heading_ball_cos"] = rng.uniform(-1, 1, n).astype(np.float32)
    match = np.repeat([1, 2], n_per_match)
    player = match * 100 + rng.integers(0, 10, n)
    return pl.DataFrame(
        {
            "match_id": match.astype(np.int32),
            "frame": np.tile(np.arange(n_per_match) * 2, 2).astype(np.int32),
            "player_id": player.astype(np.int32),
            "possession_id": (match * 1000 + np.arange(n) // 25).astype(np.int32),
            **cols,
            "in_delta_v": np.ones(n, bool),
        }
    )


def with_target(t: pl.DataFrame, omega: np.ndarray) -> pl.DataFrame:
    omega = np.clip(omega, 0, 1).astype(np.float32)
    return t.with_columns(
        pl.Series("omega", omega),
        pl.Series("projected_width_m", (0.5 + omega).astype(np.float32)),
        pl.Series("dV", (omega - 0.1).astype(np.float32)),
        pl.Series("facing_rel_cos", np.cos(3 * omega).astype(np.float32)),
        pl.Series("facing_rel_sin", np.sin(3 * omega).astype(np.float32)),
    )
