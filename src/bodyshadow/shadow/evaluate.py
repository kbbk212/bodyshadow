"""One out-of-fold evaluation of the baseline and body-aware models (phase 4b).

This is the "exact pipeline" that the pre-registration talks about: whatever runs on real passes in
`scripts/passblock_eval.py` also runs on every synthetic replicate of the minimum-detectable-effect
simulation, on every robustness arm and on the placebo. Keeping it in one function is what makes
those comparisons meaningful.

Folds are generated **once per scheme** and shared by both models, so the paired difference is
computed on identical held-out rows. Inside each training fold the baseline re-tunes its constant
shadow width; nothing else is fitted from the data.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.shadow import models
from bodyshadow.surrogate.splits import Fold, assert_no_leakage, grouped_kfold, leave_one_group_out

SCHEMES = ("possession", "match")
POSSESSION_STRIDE = 1_000_000  # possession ids are per match; this keeps the combined code unique


def with_unique_possessions(table: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Rewrite `possession_id` so it is unique **across** matches, not only within one.

    SkillCorner numbers possessions from 1 in every match, so the two pose matches share ids: the
    raw column would put possession 17 of one fixture in the training fold and possession 17 of the
    other in the test fold and call that a split. Every caller must pass the table through here
    before folds or bootstrap clusters are built from it.
    """
    col = str(cfg.passblock.cv.headline)
    key = str(cfg.passblock.cv.transfer)
    return table.with_columns(
        (pl.col(key).cast(pl.Int64) * POSSESSION_STRIDE + pl.col(col).cast(pl.Int64))
        .rank("dense")
        .cast(pl.Int32)
        .alias(col)
    )


def make_folds(table: pl.DataFrame, cfg: Config, scheme: str) -> tuple[list[Fold], np.ndarray]:
    """`(folds, groups)` for a named scheme, checked for group leakage before use."""
    cv = cfg.passblock.cv
    if scheme == "possession":
        spread = (
            table.group_by(str(cv.headline))
            .agg(pl.col(str(cv.transfer)).n_unique().alias("n"))["n"]
            .max()
        )
        if spread and spread > 1:
            raise ValueError(
                "a possession id spans more than one match: call with_unique_possessions first"
            )
        groups = table[str(cv.headline)].to_numpy()
        folds = grouped_kfold(groups, int(cv.n_splits), int(cfg.passblock.seed))
    elif scheme == "match":
        groups = table[str(cv.transfer)].to_numpy()
        folds = leave_one_group_out(groups)
    else:
        raise ValueError(f"unknown CV scheme {scheme!r}")
    assert_no_leakage(folds, groups)
    return folds, groups


def out_of_fold(
    table: pl.DataFrame,
    cfg: Config,
    scheme: str = "possession",
    kind: str | None = None,
    tune_width: bool = True,
) -> pl.DataFrame:
    """Out-of-fold `p_base` and `p_body` for every row of `table`.

    Returns `match_id, pass_id, possession_id, fold, fixed_width_m, p_base, p_body, completed`.
    `table` is the raw modelling table (one row per pass); preparation happens per fold so the
    baseline's constant can be re-tuned without leaking.
    """
    kind = kind or str(cfg.passblock.estimator)
    grid = [float(w) for w in cfg.passblock.fixed_width_grid]
    folds, _ = make_folds(table, cfg, scheme)
    base_feats, body_feats = models.base_features(cfg), models.body_features(cfg)

    n = table.height
    p_base = np.full(n, np.nan)
    p_body = np.full(n, np.nan)
    fold_id = np.full(n, -1, dtype=np.int32)
    width_of_row = np.full(n, np.nan)

    for f, (train_idx, test_idx) in enumerate(folds):
        train_raw, test_raw = table[train_idx], table[test_idx]
        width = (
            models.tune_fixed_width(train_raw, grid, cfg)
            if tune_width
            else float(cfg.passblock.fixed_shadow_width_m)
        )
        train = models.prepare_table(train_raw, cfg, width)
        test = models.prepare_table(test_raw, cfg, width)
        p_base[test_idx] = models.fit_predict(train, test, base_feats, kind, cfg)
        p_body[test_idx] = models.fit_predict(train, test, body_feats, kind, cfg)
        fold_id[test_idx] = f
        width_of_row[test_idx] = width

    return pl.DataFrame(
        {
            "match_id": table["match_id"],
            "pass_id": table["pass_id"],
            "possession_id": table["possession_id"],
            "fold": fold_id,
            "fixed_width_m": width_of_row,
            "p_base": p_base,
            "p_body": p_body,
            "completed": table["completed"].cast(pl.Int8),
        }
    )


def headline_delta(
    oof: pl.DataFrame, cfg: Config, metric: str = "log_loss"
) -> tuple[float, float, float]:
    """`(delta, lo, hi)` of one metric under the match-stratified possession-cluster bootstrap."""
    from bodyshadow.metrics import scoring

    pb = cfg.passblock
    return scoring.cluster_bootstrap_delta(
        oof,
        scoring.METRICS[metric],
        cluster=str(pb.bootstrap_cluster),
        strata=str(pb.cv.transfer),
        reps=int(pb.bootstrap_reps),
        seed=int(pb.seed),
    )


def per_fold_delta(oof: pl.DataFrame, metric: str = "log_loss") -> pl.DataFrame:
    """`fold, n, base, body, delta` — used for the two cross-match transfer folds."""
    from bodyshadow.metrics import scoring

    fn = scoring.METRICS[metric]
    rows = []
    for (fold,), chunk in oof.group_by("fold", maintain_order=True):
        y = chunk["completed"].to_numpy()
        base, body = fn(y, chunk["p_base"].to_numpy()), fn(y, chunk["p_body"].to_numpy())
        rows.append(
            {
                "fold": int(fold),
                "match_id": int(chunk["match_id"][0]),
                "n": chunk.height,
                "base": base,
                "body": body,
                "delta": body - base,
            }
        )
    return pl.DataFrame(rows).sort("fold")


def placebo_table(table: pl.DataFrame, cfg: Config, seed: int) -> pl.DataFrame:
    """`table` with the body columns shuffled **within match**, slot by slot.

    If the body-aware model still "wins" after this, the gain is not coming from whose body is
    where — it is coming from the pipeline, and something is wrong.
    """
    k = int(cfg.passblock.defenders_per_pass)
    cols: Sequence[str] = [
        f"{n}_{j + 1}" for j in range(k) for n in ("width_union", "cos_phi", "sin_phi")
    ]
    rng = np.random.default_rng(seed)
    out = []
    for _, chunk in table.group_by(str(cfg.passblock.cv.transfer), maintain_order=True):
        perm = rng.permutation(chunk.height)
        shuffled = chunk.select(cols)[perm]
        out.append(chunk.drop(cols).hstack(shuffled))
    return pl.concat(out, how="vertical")
