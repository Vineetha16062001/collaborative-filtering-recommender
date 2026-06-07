"""Data generator tests."""

from __future__ import annotations

import pytest

from cfr.data.generate import generate, train_test_split
from cfr.types import DataSpec


@pytest.mark.parametrize("seed", [11, 19])
def test_deterministic(seed: int) -> None:
    import numpy as np

    a = generate(DataSpec(n_users=100, n_items=200, n_interactions=2000, seed=seed))
    b = generate(DataSpec(n_users=100, n_items=200, n_interactions=2000, seed=seed))
    assert np.array_equal(a.users, b.users)
    assert np.array_equal(a.items, b.items)


def test_no_self_duplicates() -> None:
    panel = generate(DataSpec(n_users=50, n_items=300, n_interactions=2000))
    pairs = list(zip(panel.users.tolist(), panel.items.tolist(), strict=True))
    assert len(pairs) == len(set(pairs))


def test_split_disjoint() -> None:
    panel = generate(DataSpec(n_users=80, n_items=200, n_interactions=2000))
    train, test = train_test_split(panel, test_frac=0.1)
    train_pairs = set(zip(train.users.tolist(), train.items.tolist(), strict=True))
    test_pairs = set(zip(test.users.tolist(), test.items.tolist(), strict=True))
    assert len(train_pairs & test_pairs) == 0


def test_item_indices_in_range() -> None:
    panel = generate(DataSpec(n_users=50, n_items=200, n_interactions=2000))
    assert int(panel.items.max()) < panel.n_items
    assert int(panel.items.min()) >= 0
