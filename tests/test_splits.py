"""Grouped splitters (phase 4b, reused by phase 6).

Every optimistic out-of-sample number this project could produce would come from a leaky split, so
these are the first tests of the phase.
"""

import numpy as np
import pytest

from bodyshadow.surrogate.splits import (
    assert_no_leakage,
    grouped_kfold,
    leave_one_group_out,
)

RNG = np.random.default_rng(0)


def uneven_groups(n_groups: int = 40, n_rows: int = 500) -> np.ndarray:
    """Group labels with very uneven sizes, like possessions (a few long, many short)."""
    weights = RNG.gamma(1.5, 1.0, n_groups)
    return RNG.choice(n_groups, size=n_rows, p=weights / weights.sum())


@pytest.mark.parametrize("n_splits", [2, 3, 5])
def test_no_group_leakage(n_splits):
    groups = uneven_groups()
    folds = grouped_kfold(groups, n_splits, seed=7)
    assert_no_leakage(folds, groups)
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])


def test_no_group_leakage_leave_one_out():
    groups = np.repeat([10, 20, 30], 7)
    folds = leave_one_group_out(groups)
    assert len(folds) == 3
    assert_no_leakage(folds, groups)


def test_every_row_tested_once():
    groups = uneven_groups()
    tested = np.concatenate([test for _, test in grouped_kfold(groups, 5, seed=1)])
    assert np.array_equal(np.sort(tested), np.arange(groups.size))


def test_deterministic_with_seed():
    groups = uneven_groups()
    a = grouped_kfold(groups, 5, seed=3)
    b = grouped_kfold(groups, 5, seed=3)
    c = grouped_kfold(groups, 5, seed=4)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))
    assert not all(np.array_equal(x[1], y[1]) for x, y in zip(a, c, strict=True))


def test_folds_are_balanced_by_rows():
    """Greedy packing on row count: no fold is wildly bigger than another despite uneven groups."""
    groups = uneven_groups(n_groups=60, n_rows=900)
    sizes = np.array([test.size for _, test in grouped_kfold(groups, 5, seed=11)])
    assert sizes.max() / sizes.min() < 1.5


def test_string_groups_work():
    groups = np.array([f"m{i % 6}" for i in range(60)])
    assert_no_leakage(grouped_kfold(groups, 3, seed=0), groups)


def test_too_few_groups_raises():
    with pytest.raises(ValueError):
        grouped_kfold(np.repeat([1, 2], 5), n_splits=5, seed=0)
    with pytest.raises(ValueError):
        leave_one_group_out(np.ones(5))


def test_assert_no_leakage_catches_a_leak():
    groups = np.repeat([1, 2, 3, 4], 5)
    idx = np.arange(groups.size)
    bad = [(idx[:15], idx[10:]), (idx[10:], idx[:15])]  # rows 10-14 on both sides
    with pytest.raises(ValueError):
        assert_no_leakage(bad, groups)
