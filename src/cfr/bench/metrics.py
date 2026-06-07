"""Recommender metrics: HR@k, NDCG@k, MRR, coverage, novelty."""

from __future__ import annotations

import numpy as np

from cfr.data.generate import InteractionPanel
from cfr.types import ModelName, ModelResult


def _build_user_to_items(panel: InteractionPanel) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for u, i in zip(panel.users.tolist(), panel.items.tolist(), strict=True):
        out.setdefault(u, set()).add(i)
    return out


def evaluate(
    recs: np.ndarray,
    test_user_ids: np.ndarray,
    test_panel: InteractionPanel,
    k: int,
    n_items: int,
    item_popularity: np.ndarray,
    model: ModelName,
    fit_s: float,
    predict_s: float,
) -> ModelResult:
    truth = _build_user_to_items(test_panel)
    hits = 0
    rec_count = 0
    ndcg_sum = 0.0
    mrr_sum = 0.0
    item_seen: set[int] = set()
    novelty_sum = 0.0
    log_pops = np.log1p(item_popularity).astype("float32")
    total_log_pop = np.log1p(item_popularity.sum())
    for row_i, user in enumerate(test_user_ids.tolist()):
        if user not in truth:
            continue
        rel = truth[user]
        rec_count += 1
        first_hit_rank = None
        dcg = 0.0
        for rank, item in enumerate(recs[row_i].tolist(), start=1):
            item_seen.add(item)
            novelty_sum += total_log_pop - log_pops[item]  # higher = more novel
            if item in rel:
                dcg += 1.0 / np.log2(rank + 1)
                if first_hit_rank is None:
                    first_hit_rank = rank
        # ideal DCG: assume up to min(k, |rel|) hits at the top
        n_rel = min(k, len(rel))
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, n_rel + 1))
        if idcg > 0:
            ndcg_sum += dcg / idcg
        if first_hit_rank is not None:
            hits += 1
            mrr_sum += 1.0 / first_hit_rank
    return ModelResult(
        model=model,
        k=k,
        n_test_users=rec_count,
        hit_rate=hits / max(1, rec_count),
        ndcg=ndcg_sum / max(1, rec_count),
        mrr=mrr_sum / max(1, rec_count),
        coverage=len(item_seen) / max(1, n_items),
        novelty=float(novelty_sum / max(1, rec_count * k)),
        fit_seconds=fit_s,
        predict_seconds=predict_s,
    )
