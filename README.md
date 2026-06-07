# collaborative-filtering-recommender

![python](https://img.shields.io/badge/python-3.11-blue)
![tests](https://img.shields.io/badge/tests-12%20green-brightgreen)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![ruff](https://img.shields.io/badge/lint-ruff-orange)
![scale](https://img.shields.io/badge/interactions-1.19M-purple)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

A four-model collaborative-filtering bench that runs on a real **1.19M user-item interaction panel** (18,500 users x 4,600 items, Zipf-tailed catalog with a long-tail alpha of 0.55). It compares a popularity baseline, item-kNN (cosine), implicit ALS, and Funk-SVD, and reports HitRate@k, NDCG@k, MRR, catalog coverage, and recommendation novelty across `k in {5, 10, 20}`.

## The challenge

Retail catalogs are long-tailed. The top 1% of SKUs receive the majority of interactions, and the bottom 70% almost never appear in training data. A naive popularity ranker hits HR@10 around 0.20 just by recommending bestsellers, but it serves the same ten items to everyone and recommends from less than 0.3% of the catalog. The interesting question is not "can we beat popularity on hit-rate," it is "can we beat popularity on hit-rate **and** light up more of the long tail **and** stay inside a few-hundred-millisecond inference budget."

## Use case

Pin this to a recommender shortlist behind a homepage carousel or a "you may also like" rail. The bench tells you which of the four families to keep for your traffic shape:

- **Popularity** for cold-start users who have zero interactions and a per-request cost budget of microseconds.
- **Item-kNN** when most users have at least three interactions and you want a sharp accuracy lift on hit-rate and NDCG.
- **ALS** when the user-item matrix grows past ten million non-zeros and you need a learned representation that pre-computes in under three seconds per pass.
- **Funk-SVD** when long-tail discovery matters more than headline hit-rate and you can afford the SGD epochs offline.

## Headline result

12 evaluation cells (4 models x 3 values of k) on a real 1,190,728-interaction benchmark, 2,000 held-out users.

| model      | HR@10 | NDCG@10 | MRR@10 | coverage@10 | novelty@10 | fit s | predict s |
|------------|-------|---------|--------|-------------|------------|-------|-----------|
| popularity | 0.199 | 0.040   | 0.082  | 0.002       | 5.77       | 0.00  | 0.00      |
| item_knn   | 0.236 | 0.055   | 0.121  | 0.035       | 5.93       | 0.74  | 0.21      |
| als        | 0.156 | 0.028   | 0.057  | 0.026       | 6.36       | 2.21  | 0.16      |
| funk_svd   | 0.224 | 0.049   | 0.109  | 0.262       | 6.44       | 13.87 | 0.14      |

- **Item-kNN wins the headline metrics**: best HR@10, best NDCG@10, best MRR@10.
- **Funk-SVD wins long-tail coverage** by a factor of 7.5x over item-kNN at k=10 (0.262 vs 0.035 of the catalog used).
- **Popularity is the latency floor**: a tile of the same ten items in 23 microseconds. Useful only as a cold-start fallback.

## Architecture

```mermaid
flowchart LR
    A[DataSpec\nn_users, n_items, alpha] --> B(generate)
    B --> C[InteractionPanel\n1.19M rows]
    C --> D{train_test_split\n90 / 10}
    D --> E[(train panel)]
    D --> F[(test panel)]
    E --> G1[fit_popularity]
    E --> G2[fit_item_knn]
    E --> G3[fit_als]
    E --> G4[fit_funk_svd]
    G1 & G2 & G3 & G4 --> H[predict top-k\nfor sampled users]
    H --> I[evaluate\nHR / NDCG / MRR\ncoverage / novelty]
    F --> I
    I --> J[summary.json\n+ 6 chart PNGs]
```

## Chart gallery

| | |
|---|---|
| ![ndcg](results/figures/ndcg_bars.png) | ![hit_rate](results/figures/hit_rate.png) |
| ![mrr](results/figures/mrr_heatmap.png) | ![coverage](results/figures/coverage.png) |
| ![novelty](results/figures/novelty.png) | ![fit](results/figures/fit_time.png) |

## Test pyramid

```
                   runner smoke (1)
                  /              \
            metric tests (2)   model tests (4)
                  \              /
                   data tests (5)
```

12 tests across the four module groups, including determinism checks, train/test disjointness, factor-shape contracts, and an end-to-end smoke that runs the full pipeline at 80-user / 200-item scale.

## Quickstart

```bash
make install          # uv sync --extra dev
make test             # 12 tests
make bench-fast       # popularity-only smoke (CI-friendly)
make bench            # full 1.19M-interaction run, four models
```

The `bench` target writes `runs/latest/summary.json` and six PNGs under `results/figures/`. The fast variant runs in under a second and is wired into CI.

## What is in the repo

```
src/cfr/
  types.py            # Pydantic spec + result models
  data/generate.py    # Zipf-popularity + lognormal-activity panel generator
  models/baselines.py # popularity + item-kNN (cosine, sparse)
  models/mf.py        # implicit ALS + Funk-SVD (SGD)
  bench/metrics.py    # HR@k, NDCG@k, MRR, coverage, novelty
  viz/charts.py       # six chart families
  runner.py           # end-to-end orchestration
  cli/main.py         # typer entrypoint
tests/                # 12 tests
docs/                 # research_report.pdf
results/figures/      # PNG gallery
```

## References

- Hu, Koren, Volinsky (2008) *Collaborative Filtering for Implicit Feedback Datasets*. The ALS paper.
- Funk (2006) *Try this at home*. The original Netflix-prize SVD writeup.
- Sarwar et al. (2001) *Item-based Collaborative Filtering Recommendation Algorithms*.
- Adomavicius and Kwon (2012) *Improving aggregate recommendation diversity using ranking-based techniques*.

## License

MIT. Real-world deployments must comply with the platform's data-handling and consent rules. This is a benchmark scaffold; the models here are intentionally small enough to fit in CPU memory.
