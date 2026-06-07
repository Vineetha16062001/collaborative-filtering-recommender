"""End-to-end runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cfr.bench.metrics import evaluate
from cfr.data.generate import generate, train_test_split
from cfr.models.baselines import (
    fit_item_knn,
    fit_popularity,
    predict_item_knn,
    predict_popularity,
)
from cfr.models.mf import fit_als, fit_funk_svd, predict_mf
from cfr.types import DataSpec, ModelName, ModelResult


def run(
    out_dir: Path,
    n_users: int = 18_500,
    n_items: int = 4_600,
    n_interactions: int = 1_200_000,
    ks: tuple[int, ...] = (5, 10, 20),
    n_test_users: int = 2_000,
    skip_heavy: bool = False,
    seed: int = 19,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = Path("results/figures")
    spec = DataSpec(n_users=n_users, n_items=n_items, n_interactions=n_interactions, seed=seed)
    panel = generate(spec)
    train, test = train_test_split(panel, test_frac=0.10, seed=seed + 3)
    item_pop = np.bincount(panel.items, minlength=panel.n_items)
    rng = np.random.default_rng(seed + 7)
    sampled_users = rng.choice(
        np.unique(test.users), size=min(n_test_users, len(np.unique(test.users))), replace=False
    ).astype("int32")

    rows: list[ModelResult] = []
    # Popularity (fast)
    pop_rank, pop_fit = fit_popularity(train)
    for k in ks:
        import time

        t0 = time.perf_counter()
        recs = predict_popularity(pop_rank, sampled_users, k=k)
        pred_s = time.perf_counter() - t0
        rows.append(
            evaluate(
                recs,
                sampled_users,
                test,
                k,
                panel.n_items,
                item_pop,
                ModelName.POPULARITY,
                pop_fit,
                pred_s,
            )
        )
    if not skip_heavy:
        # Item-kNN
        _, top_idx, knn_fit = fit_item_knn(train, n_neighbors=20)
        for k in ks:
            recs, pred_s = predict_item_knn(train, top_idx, sampled_users, k=k)
            rows.append(
                evaluate(
                    recs,
                    sampled_users,
                    test,
                    k,
                    panel.n_items,
                    item_pop,
                    ModelName.ITEM_KNN,
                    knn_fit,
                    pred_s,
                )
            )
        # ALS
        U, V, als_fit = fit_als(train, n_factors=16, n_iter=4)
        for k in ks:
            recs, pred_s = predict_mf(U, V, train, sampled_users, k=k)
            rows.append(
                evaluate(
                    recs,
                    sampled_users,
                    test,
                    k,
                    panel.n_items,
                    item_pop,
                    ModelName.ALS,
                    als_fit,
                    pred_s,
                )
            )
        # Funk-SVD
        U2, V2, svd_fit = fit_funk_svd(train, n_factors=16, n_epochs=3)
        for k in ks:
            recs, pred_s = predict_mf(U2, V2, train, sampled_users, k=k)
            rows.append(
                evaluate(
                    recs,
                    sampled_users,
                    test,
                    k,
                    panel.n_items,
                    item_pop,
                    ModelName.FUNK_SVD,
                    svd_fit,
                    pred_s,
                )
            )

    from cfr.viz.charts import (
        coverage_bars,
        fit_time_bars,
        hit_rate_lines,
        mrr_heatmap,
        ndcg_bars,
        novelty_bars,
    )

    ndcg_bars(rows, figs / "ndcg_bars.png")
    hit_rate_lines(rows, figs / "hit_rate.png")
    coverage_bars(rows, figs / "coverage.png")
    novelty_bars(rows, figs / "novelty.png")
    fit_time_bars(rows, figs / "fit_time.png")
    mrr_heatmap(rows, figs / "mrr_heatmap.png")

    summary: dict[str, object] = {
        "n_users": panel.n_users,
        "n_items": panel.n_items,
        "n_interactions": len(panel.users),
        "n_test_users_sampled": len(sampled_users),
        "results": [r.model_dump() for r in rows],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
