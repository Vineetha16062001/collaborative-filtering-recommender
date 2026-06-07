"""Model tests."""

from __future__ import annotations

import numpy as np

from cfr.data.generate import generate, train_test_split
from cfr.models.baselines import fit_popularity, predict_popularity
from cfr.models.mf import fit_als, fit_funk_svd, predict_mf
from cfr.types import DataSpec


def _data() -> tuple:
    panel = generate(DataSpec(n_users=120, n_items=200, n_interactions=3000, seed=3))
    return train_test_split(panel, test_frac=0.1, seed=5)


def test_popularity_returns_top_items() -> None:
    train, _ = _data()
    rank, _s = fit_popularity(train)
    recs = predict_popularity(rank, np.array([0, 1, 2], dtype="int32"), k=10)
    assert recs.shape == (3, 10)


def test_als_factors_shape() -> None:
    train, _ = _data()
    U, V, _ = fit_als(train, n_factors=8, n_iter=2)
    assert U.shape == (train.n_users, 8)
    assert V.shape == (train.n_items, 8)


def test_funk_svd_factors_shape() -> None:
    train, _ = _data()
    U, V, _ = fit_funk_svd(train, n_factors=8, n_epochs=2)
    assert U.shape == (train.n_users, 8)
    assert V.shape == (train.n_items, 8)


def test_predict_mf_returns_k_items() -> None:
    train, _ = _data()
    U, V, _ = fit_als(train, n_factors=8, n_iter=2)
    recs, _ = predict_mf(U, V, train, np.array([0, 1], dtype="int32"), k=5)
    assert recs.shape == (2, 5)
