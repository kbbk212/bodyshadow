"""Out-of-sample scoring, calibration and cluster bootstrap confidence intervals (phase 4b).

Two models are compared on the *same* out-of-fold predictions, so every metric here is reported as
a paired difference `delta = metric_body - metric_base`. Log-loss and Brier are negatively oriented
(lower is better), so a negative delta means the body-aware model won.

The confidence interval is a **cluster bootstrap stratified by match**: possessions, not passes,
are resampled with replacement, and the number of possessions drawn from each match is held at its
observed value. Passes inside one possession share defenders and a game state, so resampling passes
would understate the uncertainty; stratifying keeps the two fixtures' weights fixed, which matters
because they are two different pairs of teams. This interval covers sampling of possessions within
these two matches and nothing else — it says nothing about match-to-match variation. The
leave-one-match-out transfer check is the only evidence we have on that.
"""

from collections.abc import Callable, Sequence

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

EPS = 1e-12  # keeps log-loss finite on predictions that land exactly at 0 or 1

Metric = Callable[[np.ndarray, np.ndarray], float]


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean binary cross-entropy in nats. The primary metric."""
    y = np.asarray(y, dtype=np.float64)
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of the probability."""
    return float(np.mean((np.asarray(y, dtype=np.float64) - _clip(p)) ** 2))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC; NaN when the rows happen to contain one class only (it happens in a resample)."""
    y = np.asarray(y)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, _clip(p)))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error over `n_bins` **quantile** bins of the prediction.

    Quantile bins, not equal-width ones: completion sits near 0.83, so equal-width bins would leave
    most of the range empty and the statistic would be dominated by a single bin.
    """
    curve = reliability_curve(y, p, n_bins)
    n = curve["n"].sum()
    if n == 0:
        return float("nan")
    gap = (curve["p_mean"] - curve["y_mean"]).abs() * curve["n"]
    return float(gap.sum() / n)


def pooled_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Every headline metric for one model's pooled out-of-fold predictions."""
    return {
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "auc": auc(y, p),
        "ece": ece(y, p, n_bins),
        "n": float(np.asarray(y).size),
        "base_rate": float(np.mean(np.asarray(y, dtype=np.float64))),
    }


METRICS: dict[str, Metric] = {"log_loss": log_loss, "brier": brier, "auc": auc, "ece": ece}


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pl.DataFrame:
    """Quantile-binned calibration curve: `bin, p_mean, y_mean, n` (empty bins dropped).

    Ties are common when a model saturates, so bins are formed by rank rather than by value: rows
    are sorted on `p` and cut into `n_bins` near-equal groups.
    """
    y = np.asarray(y, dtype=np.float64)
    p = _clip(p)
    if y.size == 0:
        return pl.DataFrame(
            schema={"bin": pl.Int32, "p_mean": pl.Float64, "y_mean": pl.Float64, "n": pl.Int32}
        )
    order = np.argsort(p, kind="stable")
    bin_of_rank = np.minimum((np.arange(y.size) * n_bins) // y.size, n_bins - 1)
    bins = np.empty(y.size, dtype=np.int32)
    bins[order] = bin_of_rank
    return (
        pl.DataFrame({"bin": bins, "p": p, "y": y})
        .group_by("bin")
        .agg(
            pl.col("p").mean().alias("p_mean"),
            pl.col("y").mean().alias("y_mean"),
            pl.len().cast(pl.Int32).alias("n"),
        )
        .sort("bin")
    )


def _cluster_index(
    frame: pl.DataFrame, cluster: str, strata: str | None
) -> tuple[list[np.ndarray], np.ndarray]:
    """Row indices per cluster, plus each cluster's stratum code (all zeros when unstratified)."""
    work = frame.with_row_index("__row")
    keys = [cluster] if strata is None else [strata, cluster]
    grouped = work.group_by(keys, maintain_order=True).agg(pl.col("__row"))
    members = [np.asarray(v, dtype=np.int64) for v in grouped["__row"].to_list()]
    if strata is None:
        return members, np.zeros(len(members), dtype=np.int64)
    _, codes = np.unique(grouped[strata].to_numpy(), return_inverse=True)
    return members, codes.astype(np.int64)


def cluster_resamples(
    frame: pl.DataFrame, cluster: str, strata: str | None, reps: int, seed: int
) -> list[np.ndarray]:
    """`reps` arrays of row indices, each drawn by resampling clusters with replacement.

    With `strata`, the draw is stratified: each stratum contributes exactly as many clusters as it
    has, so the mix of matches is identical in every replicate.
    """
    members, stratum = _cluster_index(frame, cluster, strata)
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(stratum == s) for s in np.unique(stratum)]
    out = []
    for _ in range(reps):
        picked = np.concatenate([rng.choice(b, size=b.size, replace=True) for b in blocks])
        out.append(np.concatenate([members[i] for i in picked]))
    return out


def cluster_bootstrap_delta(
    oof: pl.DataFrame,
    metric: Metric,
    cluster: str,
    strata: str | None,
    reps: int,
    seed: int,
    y_col: str = "completed",
    a_col: str = "p_base",
    b_col: str = "p_body",
) -> tuple[float, float, float]:
    """`(point, lo, hi)` for `metric(b) - metric(a)`: the point estimate and a percentile 95 % CI.

    The point estimate is computed on the observed rows, never on the bootstrap mean — the
    bootstrap supplies the interval only.
    """
    y = oof[y_col].to_numpy()
    a = oof[a_col].to_numpy()
    b = oof[b_col].to_numpy()
    point = metric(y, b) - metric(y, a)
    deltas = np.empty(reps, dtype=np.float64)
    for i, idx in enumerate(cluster_resamples(oof, cluster, strata, reps, seed)):
        deltas[i] = metric(y[idx], b[idx]) - metric(y[idx], a[idx])
    finite = deltas[np.isfinite(deltas)]
    if finite.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return point, float(lo), float(hi)


def bootstrap_metric_ci(
    oof: pl.DataFrame,
    metric: Metric,
    col: str,
    cluster: str,
    strata: str | None,
    reps: int,
    seed: int,
    y_col: str = "completed",
) -> tuple[float, float, float]:
    """The same interval for a single model's metric rather than a paired difference."""
    y = oof[y_col].to_numpy()
    p = oof[col].to_numpy()
    point = metric(y, p)
    vals = np.array(
        [metric(y[idx], p[idx]) for idx in cluster_resamples(oof, cluster, strata, reps, seed)]
    )
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return point, float(lo), float(hi)


def cluster_bootstrap_ratio(
    frame: pl.DataFrame,
    num: str,
    den: str,
    cluster: str,
    strata: str | None,
    reps: int,
    seed: int,
) -> tuple[float, float, float]:
    """`(point, lo, hi)` for `sum(num) / sum(den)` under the same stratified cluster resampling.

    Phase 7b's undercount ratio (lanes closed by the measured body / by the dot). Rows are summed
    per cluster first, so a replicate costs one draw of cluster indices, not a copy of the rows —
    the sampling scheme is `cluster_resamples`'s: clusters with replacement, each stratum keeping
    its own number of clusters.
    """
    keys = [cluster] if strata is None else [strata, cluster]
    sums = frame.group_by(keys, maintain_order=True).agg(
        pl.col(num).cast(pl.Float64).sum().alias("n"), pl.col(den).cast(pl.Float64).sum().alias("d")
    )
    n, d = sums["n"].to_numpy(), sums["d"].to_numpy()
    point = float(n.sum() / d.sum()) if d.sum() > 0 else float("nan")
    if strata is None:
        stratum = np.zeros(sums.height, dtype=np.int64)
    else:
        _, stratum = np.unique(sums[strata].to_numpy(), return_inverse=True)
    blocks = [np.flatnonzero(stratum == s) for s in np.unique(stratum)]
    rng = np.random.default_rng(seed)
    vals = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        picked = np.concatenate([rng.choice(b, size=b.size, replace=True) for b in blocks])
        dd = d[picked].sum()
        vals[i] = n[picked].sum() / dd if dd > 0 else np.nan
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return point, float(lo), float(hi)


def reliability_bands(
    oof: pl.DataFrame,
    col: str,
    cluster: str,
    strata: str | None,
    n_bins: int,
    reps: int,
    seed: int,
    y_col: str = "completed",
) -> pl.DataFrame:
    """Reliability curve for `col` with per-bin 2.5/97.5 bands from the same cluster bootstrap.

    Bin edges are fixed by the observed quantiles, not recomputed per replicate, so the bands
    describe the uncertainty of each bin's observed rate rather than of the binning itself.
    """
    y = oof[y_col].to_numpy()
    p = oof[col].to_numpy()
    observed = reliability_curve(y, p, n_bins)
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    draws = np.full((reps, n_bins), np.nan)
    for r, idx in enumerate(cluster_resamples(oof, cluster, strata, reps, seed)):
        b = np.clip(np.searchsorted(edges, p[idx], side="right") - 1, 0, n_bins - 1)
        for k in range(n_bins):
            m = b == k
            if m.any():
                draws[r, k] = y[idx][m].mean()
    lo = np.nanpercentile(draws, 2.5, axis=0)
    hi = np.nanpercentile(draws, 97.5, axis=0)
    return observed.join(
        pl.DataFrame({"bin": np.arange(n_bins, dtype=np.int32), "y_lo": lo, "y_hi": hi}),
        on="bin",
        how="left",
    )


def summarise_deltas(
    oof: pl.DataFrame,
    metrics: Sequence[str],
    cluster: str,
    strata: str | None,
    reps: int,
    seed: int,
) -> pl.DataFrame:
    """One row per metric: both models' values, the paired delta and its CI."""
    y = oof["completed"].to_numpy()
    rows = []
    for name in metrics:
        fn = METRICS[name]
        point, lo, hi = cluster_bootstrap_delta(oof, fn, cluster, strata, reps, seed)
        rows.append(
            {
                "metric": name,
                "base": fn(y, oof["p_base"].to_numpy()),
                "body": fn(y, oof["p_body"].to_numpy()),
                "delta": point,
                "lo": lo,
                "hi": hi,
            }
        )
    return pl.DataFrame(rows)


def minimum_detectable_effect(
    n: int,
    base_rate: float,
    possessions: np.ndarray,
    betas: Sequence[float],
    reps: int,
    cfg,
    bootstrap_reps: int | None = None,
    power: float = 0.8,
) -> dict:
    """The smallest planted body effect this design would reliably find, by simulation.

    For each `beta1` in `betas`, `reps` synthetic replicates are generated at the **real** sample
    size, completion rate and possession structure, and the **exact** phase 4b pipeline is run on
    each: possession-grouped 5-fold CV, per-fold tuning of the baseline's constant, then the
    match-stratified cluster bootstrap. A replicate counts as detected when the 95 % CI of
    `delta log-loss` lies entirely below 0 — the same decision rule the real data faces.

    Returns `{"mde": beta, "power": {beta: rate}, "delta": {beta: median delta}, ...}`; `mde` is
    NaN when no tested effect reaches `power`, which would itself be the finding: at this N the two
    pose matches cannot answer the question and the Phase 6 replication becomes the main test.
    """
    from bodyshadow.shadow.evaluate import out_of_fold  # deferred: evaluate imports this module
    from bodyshadow.synth.passes import generate_passes_only

    pb = cfg.passblock
    reps_ci = int(bootstrap_reps if bootstrap_reps is not None else pb.bootstrap_reps)
    n_possessions = int(np.unique(np.asarray(possessions)).size)
    k = int(pb.defenders_per_pass)
    rng = np.random.default_rng(int(pb.seed))

    rates: dict[float, float] = {}
    medians: dict[float, float] = {}
    for beta1 in betas:
        detected, deltas = 0, []
        for _ in range(int(reps)):
            rep = generate_passes_only(n, base_rate, n_possessions, float(beta1), rng, k=k)
            oof = out_of_fold(rep.table, cfg, scheme="possession")
            delta, _lo, hi = cluster_bootstrap_delta(
                oof,
                log_loss,
                cluster=str(pb.bootstrap_cluster),
                strata=str(pb.cv.transfer),
                reps=reps_ci,
                seed=int(rng.integers(1 << 30)),
            )
            deltas.append(delta)
            detected += int(np.isfinite(hi) and hi < 0.0)
        rates[float(beta1)] = detected / float(reps)
        medians[float(beta1)] = float(np.median(deltas))

    reached = [b for b in sorted(rates, key=abs) if rates[b] >= power]
    return {
        "mde": float(reached[0]) if reached else float("nan"),
        "power": rates,
        "delta": medians,
        "n": int(n),
        "n_possessions": n_possessions,
        "base_rate": float(base_rate),
        "reps": int(reps),
        "target_power": float(power),
    }
