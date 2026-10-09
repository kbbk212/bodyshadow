"""Do passers avoid shadowed teammates? The H3 pass-choice model (phase 7b).

One **choice set** per instant whose possession ends in a pass: the alternatives are that
instant's lanes (`cover_lanes`), the chosen one is the event's `player_targeted_id`. Any pass
outcome counts — choosing comes before the outcome, so nothing is filtered on it. A conditional
logit (McFadden), grouped by instant, then asks whether a closed lane is chosen less often given
its length, direction, receiver pressure and receiver detection:

    P(j chosen | set g) = exp(x_j b) / sum_{k in g} exp(x_k b)

The fitter is a vectorised Newton-Raphson on the exact conditional likelihood. statsmodels'
`ConditionalLogit` fits the same likelihood (`tests/shadow/test_choice.py` checks they agree) but
loops over groups in Python, which is too slow for 2000 match-bootstrap refits of ~13 k sets.
"""

import numpy as np
import polars as pl

GROUP = ("match_id", "instant_id")
DERIVED = {"log_lane_m": pl.col("lane_m").log()}
MAX_ITER = 50
TOL = 1e-8


def choice_table(lanes: pl.DataFrame, flag: str) -> tuple[pl.DataFrame, dict[str, int]]:
    """The choice sets: rows of `lanes` (with the 0/1 column `flag`) in sets with one chosen lane.

    Sets whose target is not among the lanes (outside the length bounds, a keeper, missing from
    tracking) have no chosen row and are dropped — counted, as the plan requires. Rows with a null
    covariate are dropped first, so a set loses its chosen row the same way.
    """
    rows = lanes.filter(pl.col("ends_in_pass") & pl.col("chosen").is_not_null())
    counts = {"sets": rows.select(pl.struct(GROUP).n_unique()).item() if rows.height else 0}
    rows = rows.with_columns(
        **{name: expr.cast(pl.Float64) for name, expr in DERIVED.items()},
        shadowed=pl.col(flag).cast(pl.Float64),
        receiver_detected_f=pl.col("receiver_detected").cast(pl.Float64),
    )
    rows = rows.drop_nulls(["shadowed", "receiver_pressure_m", "lane_m", "forward_m"])
    n_chosen = pl.col("chosen").cast(pl.Int32).sum().over(GROUP)
    rows = rows.with_columns(n_chosen.alias("_n_chosen"), pl.len().over(GROUP).alias("_n_alt"))
    if rows.filter(pl.col("_n_chosen") > 1).height:
        raise ValueError("a choice set has more than one chosen lane")
    kept = rows.filter(pl.col("_n_chosen") == 1)
    counts["sets_target_outside"] = counts["sets"] - (
        kept.select(pl.struct(GROUP).n_unique()).item() if kept.height else 0
    )
    counts["sets_kept"] = counts["sets"] - counts["sets_target_outside"]
    counts["sets_single_alternative"] = (
        kept.filter(pl.col("_n_alt") == 1).select(pl.struct(GROUP).n_unique()).item()
        if kept.height
        else 0
    )
    counts["rows"] = kept.height
    return kept.drop("_n_chosen", "_n_alt").sort(*GROUP, "receiver_id"), counts


def _design(table: pl.DataFrame, covariates: list[str]) -> tuple[np.ndarray, list[str]]:
    names = ["shadowed", *covariates]
    cols = [("receiver_detected_f" if c == "receiver_detected" else c) for c in names]
    return table.select(cols).to_numpy().astype(np.float64), names


def _group_codes(table: pl.DataFrame) -> np.ndarray:
    return table.select(pl.struct(GROUP).rank("dense").cast(pl.Int64)).to_series().to_numpy() - 1


def clogit(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """Newton-Raphson for the conditional logit; `groups` integer set ids (any order).

    Returns `beta, se, loglik, iterations, converged`. Sets with one alternative contribute
    nothing (their probability is 1 whatever `beta` is), exactly as in the textbook likelihood.
    """
    order = np.argsort(groups, kind="stable")
    X, y, g = X[order], np.asarray(y, np.float64)[order], groups[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    sizes = np.diff(np.r_[starts, g.size])
    idx = np.repeat(np.arange(starts.size), sizes)
    k = X.shape[1]
    beta = np.zeros(k)
    converged, H, ll = False, np.eye(k), float("nan")
    iterations = 0
    for iterations in range(1, MAX_ITER + 1):  # noqa: B007 - reported after the loop
        eta = X @ beta
        top = np.maximum.reduceat(eta, starts)[idx]
        e = np.exp(eta - top)
        denom = np.add.reduceat(e, starts)
        p = e / denom[idx]
        ll = float(np.sum(y * (eta - top - np.log(denom[idx]))))
        grad = X.T @ (y - p)
        xbar = np.add.reduceat(p[:, None] * X, starts)
        H = (X * p[:, None]).T @ X - xbar.T @ xbar
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        beta = beta + step
        if np.max(np.abs(step)) < TOL:
            converged = True
            break
    try:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    return {"beta": beta, "se": se, "loglik": ll, "iterations": iterations, "converged": converged}


def fit_choice(table: pl.DataFrame, covariates: list[str]) -> dict[str, float]:
    """`beta_<name>`, `se_<name>` for `shadowed` and each covariate, plus `n_sets`, `n_rows`."""
    X, names = _design(table, covariates)
    res = clogit(X, table["chosen"].cast(pl.Float64).to_numpy(), _group_codes(table))
    out: dict[str, float] = {
        "n_sets": float(table.select(pl.struct(GROUP).n_unique()).item()),
        "n_rows": float(table.height),
        "loglik": res["loglik"],
        "converged": float(res["converged"]),
    }
    for i, n in enumerate(names):
        out[f"beta_{n}"] = float(res["beta"][i])
        out[f"se_{n}"] = float(res["se"][i])
    return out


def bootstrap_choice(
    table: pl.DataFrame, covariates: list[str], cluster: str, reps: int, seed: int
) -> dict[str, float]:
    """Percentile 95 % CI of every coefficient, resampling `cluster` (matches) with replacement.

    A cluster drawn twice enters as two copies with distinct set ids. Replicates whose fit does not
    converge are counted (`failures`) and left out of the interval.
    """
    X, names = _design(table, covariates)
    y = table["chosen"].cast(pl.Float64).to_numpy()
    g = _group_codes(table)
    cl = table[cluster].to_numpy()
    ids = np.unique(cl)
    members = {c: np.flatnonzero(cl == c) for c in ids}
    rng = np.random.default_rng(seed)
    n_groups = int(g.max()) + 1 if g.size else 0
    draws, failures = [], 0
    for _ in range(int(reps)):
        pick = rng.choice(ids, size=ids.size, replace=True)
        rows = [members[c] for c in pick]
        Xb = np.concatenate([X[r] for r in rows])
        yb = np.concatenate([y[r] for r in rows])
        gb = np.concatenate([g[r] + j * n_groups for j, r in enumerate(rows)])
        res = clogit(Xb, yb, gb)
        if not res["converged"]:
            failures += 1
            continue
        draws.append(res["beta"])
    out: dict[str, float] = {"reps": float(reps), "failures": float(failures)}
    arr = np.asarray(draws)
    for i, n in enumerate(names):
        lo, hi = np.percentile(arr[:, i], [2.5, 97.5]) if arr.size else (np.nan, np.nan)
        out[f"lo_{n}"], out[f"hi_{n}"] = float(lo), float(hi)
    return out


def raw_rates(table: pl.DataFrame) -> pl.DataFrame:
    """Share of lanes chosen, shadowed vs not — the crude rates reported beside the model."""
    return (
        table.group_by("shadowed")
        .agg(
            pl.len().alias("lanes"),
            pl.col("chosen").cast(pl.Float64).mean().alias("chosen_rate"),
            pl.col("lane_m").median().alias("median_lane_m"),
            pl.col("forward_m").median().alias("median_forward_m"),
        )  # fmt: skip
        .sort("shadowed")
    )
