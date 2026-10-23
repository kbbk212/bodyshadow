"""Does facing pay off? The phase 7c models (pre-registered in `docs/phase7c_analysis_plan.md`).

- `design`: the fixed covariate list (§1.5) as a matrix: restricted (natural) cubic splines of the
  carrier's x and |y| with quantile knots, the numeric covariates, and dummies for phase of play,
  subtype, position group and match. Every column name passes the O10 guard.
- `ClusterBoot`: the match-stratified possession bootstrap, done by **cluster sums**: the design is
  fixed, so each replicate's `X'X` is a weighted sum of per-cluster blocks and only `X'y` changes
  with the outcome. That makes the power simulation (§3) as exact as the real test and cheap.
- `mde`: planted effects on the real covariate structure, residuals flipped per possession (wild
  cluster bootstrap), the exact H1 decision rule.
- `h2_rows` / `h2_test`: the out-of-match habit test with position removed and a player bootstrap.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import stats

from bodyshadow.shadow.engage import assert_no_provider_fields

NUMERIC = ("dist_carrier_m", "goal_side", "carrier_speed", "closing_speed", "n_def_between")
CATEGORICAL = ("phase_type", "subtype", "position_group", "match_id")
SPLINES = (("carrier_x_m", "spline_df_x"), ("carrier_abs_y_m", "spline_df_y"))
# Harrell's knot quantiles for a restricted cubic spline with k knots (k - 1 columns)
RCS_QUANTILES = {
    3: (0.10, 0.50, 0.90),
    4: (0.05, 0.35, 0.65, 0.95),
    5: (0.05, 0.275, 0.50, 0.725, 0.95),
    6: (0.05, 0.23, 0.41, 0.59, 0.77, 0.95),
}


def rcs_knots(x: np.ndarray, df: int) -> np.ndarray:
    return np.quantile(np.asarray(x, np.float64), RCS_QUANTILES[int(df) + 1])


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted cubic spline basis: `x` plus `len(knots) - 2` cubic terms, linear in the tails."""
    x = np.asarray(x, np.float64)
    k = np.asarray(knots, np.float64)
    scale = (k[-1] - k[0]) ** 2
    cols = [x]
    for j in range(k.size - 2):
        t = (
            np.maximum(x - k[j], 0) ** 3
            - np.maximum(x - k[-2], 0) ** 3 * (k[-1] - k[j]) / (k[-1] - k[-2])
            + np.maximum(x - k[-1], 0) ** 3 * (k[-2] - k[j]) / (k[-1] - k[-2])
        )
        cols.append(t / scale)
    return np.column_stack(cols)


def analysis_rows(units: pl.DataFrame, extra: tuple[str, ...] = ()) -> pl.DataFrame:
    """Kept units with every covariate (and `extra` columns) present; `carrier_abs_y_m` added."""
    need = [
        "progress_m",
        "facing_cos",
        *NUMERIC,
        *CATEGORICAL,
        "carrier_x_m",
        "carrier_y_m",
        *extra,
    ]
    return (
        units.filter(pl.col("drop_reason").is_null())
        .drop_nulls(need)
        .with_columns(pl.col("carrier_y_m").abs().alias("carrier_abs_y_m"))
    )


@dataclass(frozen=True)
class Design:
    X: np.ndarray
    names: list[str]

    def col(self, name: str) -> int:
        return self.names.index(name)


def design(rows: pl.DataFrame, cfg, exposure: tuple[str, ...] = ("facing_cos",)) -> Design:
    """Intercept, `exposure` columns, numeric covariates, splines, then categorical dummies."""
    e = cfg.engage
    cols, names = [np.ones(rows.height)], ["intercept"]
    for c in (*exposure, *NUMERIC):
        cols.append(rows[c].cast(pl.Float64).to_numpy())
        names.append(c)
    for c, key in SPLINES:
        x = rows[c].cast(pl.Float64).to_numpy()
        b = rcs_basis(x, rcs_knots(x, int(e[key])))
        cols.extend(b.T)
        names.extend(f"{c}_rcs{j}" for j in range(b.shape[1]))
    for c in CATEGORICAL:
        v = rows[c].cast(pl.String).to_numpy()
        levels = sorted(set(v))
        for lev in levels[1:]:
            cols.append((v == lev).astype(np.float64))
            names.append(f"{c}={lev}")
    assert_no_provider_fields(names)
    return Design(np.column_stack(cols), names)


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


# --------------------------------------------------------------------------- cluster bootstrap


def cluster_codes(rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """`(code per row, stratum per cluster)`: possessions unique across matches, strata = match."""
    key = rows.select(
        pl.col("match_id").cast(pl.Int64) * 1_000_000 + pl.col("possession_id").cast(pl.Int64)
    ).to_series()
    uniq, codes = np.unique(key.to_numpy(), return_inverse=True)
    return codes.astype(np.int64), (uniq // 1_000_000).astype(np.int64)


def cluster_weights(strata: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """`(reps, K)` multinomial counts: each match contributes as many draws as it has clusters."""
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    W = np.zeros((int(reps), strata.size))
    for r in range(int(reps)):
        picked = np.concatenate([rng.choice(b, size=b.size, replace=True) for b in blocks])
        W[r] = np.bincount(picked, minlength=strata.size)
    return W


class ClusterBoot:
    """Bootstrap of one OLS coefficient for a fixed design, by per-cluster sufficient statistics."""

    def __init__(self, X: np.ndarray, codes: np.ndarray, W: np.ndarray, j: int):
        self.X, self.codes, self.W, self.j = X, codes, W, j
        k, p = W.shape[1], X.shape[1]
        order = np.argsort(codes, kind="stable")
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        M = np.empty((k, p * p))
        for c, idx in enumerate(np.split(order, bounds)):
            Xc = X[idx]
            M[c] = (Xc.T @ Xc).ravel()
        A = (W @ M).reshape(-1, p, p)
        # pinv: a rare dummy level can vanish from a replicate; the exposure stays identified
        self.row = np.linalg.pinv(A)[:, j, :]  # (reps, p)
        self.full_row = np.linalg.pinv(X.T @ X)[j]

    def coef(self, y: np.ndarray) -> tuple[float, np.ndarray]:
        """`(point estimate, bootstrap replicates)` of coefficient `j` for outcome `y`."""
        G = np.zeros((self.W.shape[1], self.X.shape[1]))
        np.add.at(G, self.codes, self.X * y[:, None])
        rhs = self.W @ G
        return float(self.full_row @ G.sum(0)), (self.row * rhs).sum(1)


def summarise(point: float, boot: np.ndarray, scale: float = 1.0) -> dict:
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"coef": point * scale, "lo": float(lo) * scale, "hi": float(hi) * scale,
            "reps": int(boot.size)}  # fmt: skip


# --------------------------------------------------------------------------- H1, LOMO, MDE


def lomo_signs(rows: pl.DataFrame, cfg, exposure: str = "facing_cos") -> list[float]:
    """The exposure coefficient refitted without each match."""
    out = []
    for mid in sorted(rows["match_id"].unique().to_list()):
        sub = rows.filter(pl.col("match_id") != mid)
        d = design(sub, cfg, (exposure,))
        out.append(float(ols(d.X, sub["progress_m"].cast(pl.Float64).to_numpy())[d.col(exposure)]))
    return out


def mde(rows: pl.DataFrame, cfg, effects, reps: int, boot_reps: int, seed: int) -> dict:
    """Power of the H1 rule at each planted effect `b` (metres of progress per +0.1 cos)."""
    y = rows["progress_m"].cast(pl.Float64).to_numpy()
    full = design(rows, cfg)
    j = full.col("facing_cos")
    cov = np.delete(full.X, j, axis=1)
    yhat = cov @ ols(cov, y)
    resid = y - yhat
    f = rows["facing_cos"].cast(pl.Float64).to_numpy()
    codes, strata = cluster_codes(rows)
    boot = ClusterBoot(full.X, codes, cluster_weights(strata, boot_reps, seed), j)
    rng = np.random.default_rng(seed + 1)
    sd_ratio = float(np.std(f) / np.std(y))
    power, median_coef = {}, {}
    for b in effects:
        hits, coefs = 0, []
        for _ in range(int(reps)):
            s = rng.choice([-1.0, 1.0], size=strata.size)[codes]
            ystar = yhat - 10.0 * float(b) * (f - f.mean()) + resid * s
            point, reps_b = boot.coef(ystar)
            hits += bool(np.percentile(reps_b, 97.5) < 0)
            coefs.append(point / 10.0)
        power[float(b)] = hits / int(reps)
        median_coef[float(b)] = float(np.median(coefs))
    return {
        "effects_m_per_0_1_cos": [float(b) for b in effects],
        "power": power,
        "median_recovered_coef": median_coef,
        "standardised": {float(b): float(10.0 * b * sd_ratio) for b in effects},
        "false_positive_rate": power.get(0.0),
        "reps": int(reps),
        "bootstrap_reps": int(boot_reps),
        "n_units": rows.height,
        "n_clusters": int(strata.size),
        "sd_progress_m": float(np.std(y)),
        "sd_facing_cos": float(np.std(f)),
    }


def h1(rows: pl.DataFrame, cfg, exposure: str = "facing_cos", outcome: str = "progress_m",
       extra: tuple[str, ...] = (), reps: int | None = None) -> dict:  # fmt: skip
    """OLS coefficient of `exposure` per +0.1, with the match-stratified possession bootstrap."""
    e = cfg.engage
    d = design(rows, cfg, (exposure, *extra))
    codes, strata = cluster_codes(rows)
    W = cluster_weights(strata, int(reps or e.bootstrap_reps), int(e.seed))
    point, boot = ClusterBoot(d.X, codes, W, d.col(exposure)).coef(
        rows[outcome].cast(pl.Float64).to_numpy()
    )
    return {**summarise(point, boot, 0.1), "n_units": rows.height, "n_clusters": int(strata.size)}


def logit_h1(rows: pl.DataFrame, cfg, outcome: str, exposure: str = "facing_cos",
             reps: int | None = None) -> dict:  # fmt: skip
    """Logit arm: the exposure's log-odds coefficient per +0.1, same cluster bootstrap (refits)."""
    e = cfg.engage
    d = design(rows, cfg, (exposure,))
    y = rows[outcome].cast(pl.Float64).to_numpy()
    codes, strata = cluster_codes(rows)
    W = cluster_weights(strata, int(reps or e.bootstrap_reps), int(e.seed))
    j = d.col(exposure)
    beta = _logit(d.X, y, np.ones(y.size), None)
    boots, failed = [], 0
    for w in W:
        b = _logit(d.X, y, w[codes], beta)
        if b is None:
            failed += 1
        else:
            boots.append(b[j])
    out = summarise(float(beta[j]), np.asarray(boots), 0.1)
    return {**out, "failed": failed, "n_units": rows.height, "events": int(y.sum())}


def _logit(X, y, w, start, iters: int = 25, ridge: float = 1e-6):
    """Weighted logistic regression by Newton; None when it does not converge."""
    beta = np.zeros(X.shape[1]) if start is None else start.copy()
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        g = X.T @ (w * (y - p)) - ridge * beta
        H = (X * (w * p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            return beta
    return None


# --------------------------------------------------------------------------- H2


def residuals(rows: pl.DataFrame, cfg, outcome: str = "progress_m") -> np.ndarray:
    """Outcome beyond what the situation predicts: the H1 model without the exposure."""
    d = design(rows, cfg, ())
    y = rows[outcome].cast(pl.Float64).to_numpy()
    return y - d.X @ ols(d.X, y)


def h2_rows(rows: pl.DataFrame, resid: np.ndarray, habits: pl.DataFrame, habit: str, cfg,
            min_covered_s: float, other_only: bool = True) -> pl.DataFrame:  # fmt: skip
    """Per `(match, player)` with >= `engage.min_units` units: mean residual `R` and the habit.

    The habit is the covered-seconds-weighted mean over the player's matches with
    >= `min_covered_s` covered, **excluding the row's own match** (`other_only`); the same-match
    arm sets `other_only=False` and reads that match only.
    """
    pm = (
        rows.with_columns(pl.Series("resid", resid))
        .group_by("match_id", "player_id")
        .agg(
            pl.len().alias("n"),
            pl.col("resid").mean().alias("R"),
            pl.col("position_group").cast(pl.String).mode().first().alias("position_group"),
        )
        .filter(pl.col("n") >= int(cfg.engage.min_units))
    )
    h = habits.filter(pl.col("covered_s") >= min_covered_s).select(
        pl.col("match_id").alias("h_match"), "player_id", "covered_s", pl.col(habit).alias("h")
    )
    joined = pm.join(h, on="player_id", how="inner")
    same = pl.col("h_match") == pl.col("match_id")
    keep = ~same if other_only else same
    hab = (
        joined.filter(keep)
        .group_by("match_id", "player_id")
        .agg(
            ((pl.col("h") * pl.col("covered_s")).sum() / pl.col("covered_s").sum()).alias("habit"),
            pl.col("h_match").n_unique().alias("habit_matches"),
        )
    )
    return pm.join(hab, on=["match_id", "player_id"], how="inner").sort("match_id", "player_id")


def centred(df: pl.DataFrame, cols=("R", "habit")) -> pl.DataFrame:
    return df.with_columns(
        [(pl.col(c) - pl.col(c).mean().over("position_group")).alias(f"{c}_c") for c in cols]
    )


def h2_test(df: pl.DataFrame, reps: int, seed: int) -> dict:
    """Pearson / Spearman r of habit vs R, raw and position-removed; player-cluster bootstrap."""
    d = centred(df)
    players = d["player_id"].to_numpy()
    uniq, codes = np.unique(players, return_inverse=True)
    members = [np.flatnonzero(codes == i) for i in range(uniq.size)]
    out = {"n_rows": d.height, "n_players": int(uniq.size)}
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([members[i] for i in rng.integers(0, uniq.size, uniq.size)])
             for _ in range(int(reps))]  # fmt: skip
    for label, (a, b) in {"raw": ("habit", "R"), "position_removed": ("habit_c", "R_c")}.items():
        x, y = d[a].to_numpy().astype(np.float64), d[b].to_numpy().astype(np.float64)
        r = float(np.corrcoef(x, y)[0, 1]) if d.height >= 3 else float("nan")
        vals = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in draws])
        vals = vals[np.isfinite(vals)]
        lo, hi = np.percentile(vals, [2.5, 97.5]) if vals.size else (np.nan, np.nan)
        rho = float(stats.spearmanr(x, y).statistic) if d.height >= 3 else float("nan")
        out[label] = {"r": r, "lo": float(lo), "hi": float(hi), "spearman": rho}
    return out


def h2_mdc(n_players: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable |r| (Fisher z approximation, n = distinct players)."""
    if n_players <= 3:
        return float("nan")
    z = (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.sqrt(n_players - 3)
    return float(np.tanh(z))
