"""Grouped cross-validation splitters, shared by phase 4b and phase 6.

Every split here is *grouped*: a group (a possession, a match, a player) is never partly in train
and partly in test. That is the only defence we have against optimistic out-of-sample numbers when
consecutive rows are near-duplicates of each other — adjacent passes of one possession share the
same defenders in nearly the same places, and frames of one player share the same body.

`grouped_kfold` does not use `sklearn.model_selection.GroupKFold`: that splitter is deterministic
but unseeded (it fills folds by descending group size), so there is no way to vary the assignment.
Ours shuffles the unique groups with the seed and then assigns each in turn to the currently
smallest fold, which keeps folds balanced in *rows* while staying reproducible from the seed alone.
"""

import numpy as np

Fold = tuple[np.ndarray, np.ndarray]


def _as_codes(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group labels as integer codes `(codes, uniques)`; works for strings and numbers alike."""
    uniques, codes = np.unique(np.asarray(groups), return_inverse=True)
    return codes.astype(np.int64), uniques


def grouped_kfold(groups: np.ndarray, n_splits: int, seed: int) -> list[Fold]:
    """`n_splits` (train_idx, test_idx) pairs whose test sets partition the rows by group.

    Groups are shuffled by `seed` and then greedily packed into the fold that currently holds the
    fewest rows, so folds are balanced by row count even when group sizes are very uneven.
    """
    codes, uniques = _as_codes(groups)
    n_groups = uniques.size
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")
    if n_groups < n_splits:
        raise ValueError(f"{n_groups} groups cannot fill {n_splits} folds")

    sizes = np.bincount(codes, minlength=n_groups)
    order = np.random.default_rng(seed).permutation(n_groups)
    fold_of_group = np.empty(n_groups, dtype=np.int64)
    fold_rows = np.zeros(n_splits, dtype=np.int64)
    for g in order:
        f = int(np.argmin(fold_rows))
        fold_of_group[g] = f
        fold_rows[f] += int(sizes[g])

    fold_of_row = fold_of_group[codes]
    all_idx = np.arange(codes.size)
    return [(all_idx[fold_of_row != f], all_idx[fold_of_row == f]) for f in range(n_splits)]


def leave_one_group_out(groups: np.ndarray) -> list[Fold]:
    """One fold per distinct group: train on every other group, test on that one.

    With `groups = match_id` over the two pose matches this is the cross-match transfer check —
    two folds, each training on one fixture and testing on another with four different teams.
    """
    codes, uniques = _as_codes(groups)
    if uniques.size < 2:
        raise ValueError("leave-one-group-out needs at least 2 groups")
    all_idx = np.arange(codes.size)
    return [(all_idx[codes != g], all_idx[codes == g]) for g in range(uniques.size)]


def assert_no_leakage(folds: list[Fold], groups: np.ndarray) -> None:
    """Raise unless every fold is group-disjoint and every row is tested exactly once."""
    codes, _ = _as_codes(groups)
    tested = np.zeros(codes.size, dtype=np.int64)
    for i, (train, test) in enumerate(folds):
        if set(codes[train].tolist()) & set(codes[test].tolist()):
            raise ValueError(f"fold {i}: a group appears in both train and test")
        if train.size == 0 or test.size == 0:
            raise ValueError(f"fold {i}: empty train or test side")
        tested[test] += 1
    if not np.array_equal(tested, np.ones_like(tested)):
        raise ValueError("folds do not test every row exactly once")
