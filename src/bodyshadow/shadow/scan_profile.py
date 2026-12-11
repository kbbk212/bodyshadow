"""Head-scanning profile per player (phase 7h follow-up, 11 Dec; descriptive, decides nothing).

Who scans more before a pass, within the one 3D match each player appears in: the mean number of
scans per moment (4 s before a pass, counted after 7h D2's rolling median), an interval from
resampling whole possessions (moments in one possession share head turns), and the difference from
the player's position-group mean.
"""

import numpy as np
import polars as pl


def player_profile(
    rows: pl.DataFrame, col: str, min_moments: int, reps: int, seed: int
) -> pl.DataFrame:
    """One row per (match_id, player_id) with at least `min_moments` moments.

    `rows` needs match_id, player_id, possession_id, position_group and `col`. Columns out: n,
    possessions, mean, lo95, hi95, position_mean (mean of the qualifying players' means in the
    group), vs_position.
    """
    rng = np.random.default_rng(seed)
    d = rows.filter(pl.col(col).is_not_null())
    out = []
    for (m, p, g), x in d.group_by("match_id", "player_id", "position_group", maintain_order=True):
        if x.height < min_moments:
            continue
        per = x.group_by("possession_id").agg(
            pl.col(col).cast(pl.Float64).sum().alias("s"), pl.len().alias("n")
        )
        s, n = per["s"].to_numpy(), per["n"].to_numpy().astype(np.float64)
        idx = rng.integers(0, s.size, (reps, s.size))
        boot = s[idx].sum(axis=1) / n[idx].sum(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.append(
            {
                "match_id": int(m),
                "player_id": int(p),
                "position_group": str(g),
                "n": x.height,
                "possessions": int(s.size),
                "mean": float(s.sum() / n.sum()),
                "lo95": float(lo),
                "hi95": float(hi),
            }
        )
    prof = pl.DataFrame(out)
    if prof.is_empty():
        return prof
    return prof.with_columns(
        pl.col("mean").mean().over("position_group").alias("position_mean")
    ).with_columns((pl.col("mean") - pl.col("position_mean")).alias("vs_position"))
