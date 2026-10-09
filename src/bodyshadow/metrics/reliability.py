"""Split-half reliability, Spearman-Brown, bootstrap intervals, partial correlation (phase 7).

A metric is a property of the defender, not noise, if two independent halves of the same player's
data agree across players. A *unit* is what gets split — a match (across-match reliability, the
trait question) or a possession (within-match reliability, which says only that the metric is
stable inside one game). Each unit carries a value (already a mean over its frames) and a weight
(its exposure); a half is the weight-averaged value of its units.

`docs/phase7_analysis_plan.md` fixes how these are used.
"""

from collections.abc import Callable

import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr

SPLITS = ("odd_even", "random")


def spearman_brown(r: float, k: float = 2.0) -> float:
    """Reliability of a measure `k` times as long as the one with reliability `r`."""
    return float(k * r / (1.0 + (k - 1.0) * r)) if np.isfinite(r) else float("nan")


def lengthening_for(r_full: float, target: float = 0.8) -> float:
    """How many times more data reaches `target` reliability (Spearman-Brown prophecy)."""
    if not np.isfinite(r_full) or r_full <= 0:
        return float("inf")
    return float(target * (1 - r_full) / (r_full * (1 - target)))


def halves(
    units: pl.DataFrame,
    split: str = "odd_even",
    min_weight: float = 0.0,
    min_units: int = 2,
    rng: np.random.Generator | None = None,
) -> pl.DataFrame:
    """Per player: half A and half B (weight-averaged), their weights and unit counts.

    `units`: `player_id, order, value, weight` (order = chronological rank within the player).
    `odd_even` alternates units by order (A = 1st, 3rd, ...); `random` shuffles each player's units
    and gives half to each side (the odd one out at random). Players with fewer than `min_units`
    units, or a half below `min_weight`, are dropped.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    u = units.filter(pl.col("value").is_not_null() & (pl.col("weight") > 0))
    u = u.with_columns(pl.len().over("player_id").alias("_n")).filter(pl.col("_n") >= min_units)
    if split == "odd_even":
        rank = pl.col("order").rank("ordinal").over("player_id")
        u = u.with_columns(((rank - 1) % 2 == 0).alias("_a"))
    else:
        if rng is None:
            raise ValueError("a random split needs an rng")
        u = u.with_columns(pl.Series("_r", rng.random(u.height)))
        rank = pl.col("_r").rank("ordinal").over("player_id")
        n = pl.col("_n")
        odd_goes_a = pl.Series("_coin", rng.random(u.height) < 0.5)
        u = u.with_columns(odd_goes_a)
        cut = (n // 2) + ((n % 2 == 1) & pl.col("_coin").first().over("player_id")).cast(pl.Int64)
        u = u.with_columns((rank <= cut).alias("_a"))
    wv = pl.col("value") * pl.col("weight")
    out = (
        u.group_by("player_id")
        .agg(
            (wv.filter(pl.col("_a")).sum() / pl.col("weight").filter(pl.col("_a")).sum()).alias(
                "a"
            ),
            (wv.filter(~pl.col("_a")).sum() / pl.col("weight").filter(~pl.col("_a")).sum()).alias(
                "b"
            ),
            pl.col("weight").filter(pl.col("_a")).sum().alias("w_a"),
            pl.col("weight").filter(~pl.col("_a")).sum().alias("w_b"),
            pl.col("_a").sum().alias("n_a"),
            (~pl.col("_a")).sum().alias("n_b"),
        )
        .filter((pl.col("w_a") >= min_weight) & (pl.col("w_b") >= min_weight))
        .sort("player_id")
    )
    return out


def split_half(a: np.ndarray, b: np.ndarray) -> dict:
    """`r_half` (Pearson), its Spearman twin, and `r_full` (Spearman-Brown)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return {"n": int(a.size), "r_half": float("nan"), "rho_half": float("nan"),
                "r_full": float("nan")}  # fmt: skip
    r = float(pearsonr(a, b).statistic)
    return {"n": int(a.size), "r_half": r, "rho_half": float(spearmanr(a, b).statistic),
            "r_full": spearman_brown(r)}  # fmt: skip


def bootstrap_players(
    a: np.ndarray, b: np.ndarray, stat: Callable[[np.ndarray, np.ndarray], float], reps: int,
    seed: int,
) -> tuple[float, float]:  # fmt: skip
    """95 % percentile interval of `stat(a, b)` resampling players with replacement."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, a.size, a.size)
        if np.std(a[i]) > 0 and np.std(b[i]) > 0:
            vals.append(stat(a[i], b[i]))
    vals = np.asarray(vals)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def r_full_of(a: np.ndarray, b: np.ndarray) -> float:
    return spearman_brown(float(np.corrcoef(a, b)[0, 1]))


def reliability(
    units: pl.DataFrame, min_weight: float, reps: int, halvings: int, seed: int,
    min_units: int = 2,
) -> dict:  # fmt: skip
    """The full report for one metric: odd/even split-half with a bootstrap CI over players, the
    mean and spread of `r_full` over random halvings, and the lengthening needed for 0.8."""
    h = halves(units, "odd_even", min_weight, min_units)
    res = split_half(h["a"].to_numpy(), h["b"].to_numpy())
    lo, hi = bootstrap_players(h["a"].to_numpy(), h["b"].to_numpy(), r_full_of, reps, seed)
    rng = np.random.default_rng(seed + 1)
    rand = []
    for _ in range(halvings):
        hr = halves(units, "random", min_weight, min_units, rng)
        if hr.height >= 3:
            rand.append(split_half(hr["a"].to_numpy(), hr["b"].to_numpy())["r_full"])
    rand = np.asarray([r for r in rand if np.isfinite(r)])
    units_per_player = (h["n_a"] + h["n_b"]).to_numpy() if h.height else np.array([0])
    return {
        **res,
        "r_full_lo": lo,
        "r_full_hi": hi,
        "random_mean": float(rand.mean()) if rand.size else float("nan"),
        "random_p5": float(np.percentile(rand, 5)) if rand.size else float("nan"),
        "random_p95": float(np.percentile(rand, 95)) if rand.size else float("nan"),
        "random_all": rand.tolist(),
        "units_per_player_median": float(np.median(units_per_player)),
        "lengthening_for_0_8": lengthening_for(res["r_full"]),
    }


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Pearson correlation of `x` and `y` after removing the linear effect of `z` from both.

    `z` is one covariate `(n,)` or several `(n, k)` (e.g. speed plus position-group dummies).
    """
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    z = np.asarray(z, np.float64).reshape(x.size, -1)
    Z = np.column_stack([np.ones(x.size), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_corr(
    x: np.ndarray, y: np.ndarray, reps: int, seed: int, z: np.ndarray | None = None
) -> dict:
    """Pearson r (or partial r given `z`) with a percentile 95 % CI over players."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    f = (lambda i: partial_corr(x[i], y[i], z[i])) if z is not None else (
        lambda i: float(np.corrcoef(x[i], y[i])[0, 1]))  # fmt: skip
    idx = np.arange(x.size)
    point = f(idx) if x.size >= 3 else float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, x.size, x.size)
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            vals.append(f(i))
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals.size else (np.nan, np.nan)
    return {"n": int(x.size), "r": point, "lo": float(lo), "hi": float(hi)}
