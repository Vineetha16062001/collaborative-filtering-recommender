"""Popularity + Item-kNN baselines."""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import csr_matrix

from cfr.data.generate import InteractionPanel


def fit_popularity(train: InteractionPanel) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    counts = np.bincount(train.items, minlength=train.n_items)
    rank = np.argsort(-counts).astype("int32")
    return rank, time.perf_counter() - t


def predict_popularity(top_items: np.ndarray, user_ids: np.ndarray, k: int = 10) -> np.ndarray:
    return np.tile(top_items[:k], (len(user_ids), 1))


def build_user_item_matrix(panel: InteractionPanel) -> csr_matrix:
    return csr_matrix(
        (panel.ratings, (panel.users, panel.items)),
        shape=(panel.n_users, panel.n_items),
    )


def fit_item_knn(
    train: InteractionPanel, n_neighbors: int = 50
) -> tuple[csr_matrix, np.ndarray, float]:
    t = time.perf_counter()
    M = build_user_item_matrix(train).T.tocsr()
    # cosine: normalize rows
    norms = np.sqrt(M.multiply(M).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    M_norm = M.multiply(1.0 / norms[:, None]).tocsr()
    sims = (M_norm @ M_norm.T).toarray().astype("float32")
    np.fill_diagonal(sims, 0)
    # Keep top-n_neighbors per item
    top_idx = np.argpartition(-sims, n_neighbors, axis=1)[:, :n_neighbors]
    fit_s = time.perf_counter() - t
    return M_norm, top_idx, fit_s


def predict_item_knn(
    train: InteractionPanel, top_idx: np.ndarray, user_ids: np.ndarray, k: int = 10
) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    user_mat = build_user_item_matrix(train).tocsr()
    item_pops = np.bincount(train.items, minlength=train.n_items)
    recs = np.zeros((len(user_ids), k), dtype="int32")
    for i, u in enumerate(user_ids):
        seen = set(user_mat[u].indices.tolist())
        scores = np.zeros(train.n_items, dtype="float32")
        for item in seen:
            scores[top_idx[item]] += 1.0
        for s in seen:
            scores[s] = -np.inf
        order = np.argsort(-item_pops) if scores.max() <= 0 else np.argsort(-scores)
        recs[i] = order[:k]
    return recs, time.perf_counter() - t
