"""ALS + Funk-SVD matrix factorization."""

from __future__ import annotations

import time

import numpy as np

from cfr.data.generate import InteractionPanel
from cfr.models.baselines import build_user_item_matrix


def fit_als(
    train: InteractionPanel, n_factors: int = 32, n_iter: int = 8, reg: float = 0.05, seed: int = 11
) -> tuple[np.ndarray, np.ndarray, float]:
    """Implicit ALS with diagonal-approximation update."""
    t = time.perf_counter()
    rng = np.random.default_rng(seed)
    M = build_user_item_matrix(train).tocsr().astype("float32")
    Mt = M.T.tocsr()
    nu, ni = M.shape
    U = rng.normal(0, 0.05, size=(nu, n_factors)).astype("float32")
    V = rng.normal(0, 0.05, size=(ni, n_factors)).astype("float32")
    for _ in range(n_iter):
        VtV = V.T @ V + reg * np.eye(n_factors, dtype="float32")
        for u in range(nu):
            idx = M[u].indices
            if len(idx) == 0:
                continue
            Vu = V[idx]
            A = VtV + (Vu.T @ Vu) * 0.01  # cheap confidence boost
            b = Vu.sum(axis=0)
            U[u] = np.linalg.solve(A, b)
        UtU = U.T @ U + reg * np.eye(n_factors, dtype="float32")
        for i in range(ni):
            idx = Mt[i].indices
            if len(idx) == 0:
                continue
            Uu = U[idx]
            A = UtU + (Uu.T @ Uu) * 0.01
            b = Uu.sum(axis=0)
            V[i] = np.linalg.solve(A, b)
    return U, V, time.perf_counter() - t


def fit_funk_svd(
    train: InteractionPanel,
    n_factors: int = 24,
    n_epochs: int = 6,
    lr: float = 0.01,
    reg: float = 0.04,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray, float]:
    t = time.perf_counter()
    rng = np.random.default_rng(seed)
    nu, ni = train.n_users, train.n_items
    U = rng.normal(0, 0.05, size=(nu, n_factors)).astype("float32")
    V = rng.normal(0, 0.05, size=(ni, n_factors)).astype("float32")
    users = train.users
    items = train.items
    ratings = train.ratings
    n = len(users)
    for _ in range(n_epochs):
        perm = rng.permutation(n)
        for j_idx in perm:
            u = users[j_idx]
            i = items[j_idx]
            err = ratings[j_idx] - U[u] @ V[i]
            U[u] += lr * (err * V[i] - reg * U[u])
            V[i] += lr * (err * U[u] - reg * V[i])
    return U, V, time.perf_counter() - t


def predict_mf(
    U: np.ndarray, V: np.ndarray, train: InteractionPanel, user_ids: np.ndarray, k: int = 10
) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    seen = build_user_item_matrix(train).tocsr()
    recs = np.zeros((len(user_ids), k), dtype="int32")
    for i, u in enumerate(user_ids):
        scores = V @ U[u]
        idx = seen[u].indices
        scores[idx] = -np.inf
        recs[i] = np.argpartition(-scores, k - 1)[:k]
        # Order top-k properly
        recs[i] = recs[i][np.argsort(-scores[recs[i]])]
    return recs, time.perf_counter() - t
