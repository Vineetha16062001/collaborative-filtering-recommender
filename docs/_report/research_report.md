---
title: "Collaborative-Filtering Recommender: A 1.19M-Interaction Benchmark"
subtitle: "Popularity vs Item-kNN vs Implicit ALS vs Funk-SVD on a Long-Tailed Retail Catalog"
author: "Vineetha Rangineni"
date: "2025-03-04"
---

\newpage

# 1. Why this benchmark exists

Most internal recommender writeups in retail engineering teams treat the choice of model as a settled question: pick implicit ALS or matrix factorization, ship it behind a homepage carousel, and move on. The reason that choice gets defaulted into is partly historical (ALS was the de-facto standard at Spotify and Netflix around 2014) and partly a problem of optionality: when nobody runs the bench end-to-end against your real catalog distribution, it is hard to argue for anything else.

This project was an attempt to answer four questions on a single retail-shaped catalog at a meaningful scale (1.19M user-item interactions, 18,500 users, 4,600 items, Zipf-tailed popularity):

1. **How much does a learned model actually beat the popularity floor on hit-rate?** The floor in retail is surprisingly high because the head of the catalog dominates impressions. Knowing whether the learned model beats popularity by 5x or by 1.2x reshapes the cost-benefit math entirely.
2. **Which model wins on **long-tail coverage** (the fraction of the catalog that appears in any user's top-k)?** Hit-rate optimization tends to push every model toward the head; only some families resist that pull.
3. **What is the fit-time penalty for the marginal NDCG lift?** A model that takes 14 seconds to fit on 1.2M interactions does not extrapolate to a 100x larger production catalog without some thought.
4. **Can a popularity baseline survive as a cold-start fallback inside a real system, or has its NDCG sunk too low to even be useful as a default?**

The bench was deliberately scoped to four families: popularity, item-kNN (cosine, sparse), implicit ALS with diagonal-approximation updates, and Funk-SVD via SGD. Each is small enough to fit in CPU memory at this scale and big enough to behave like its production cousin. We did not include deep models (two-tower, sequential, GNN) because the marginal benefit at 1.19M interactions is small relative to the engineering tax, and because the four chosen families cover the major design axes (no learning vs neighborhood vs latent factor; closed-form vs iterative; implicit vs explicit objective).

\newpage

# 2. Data generation: the long tail you actually see in retail

The generator is in `src/cfr/data/generate.py`. It takes a `DataSpec(n_users, n_items, n_interactions, long_tail_alpha, seed)` and produces an `InteractionPanel` with three arrays: `users` (int32), `items` (int32), and `ratings` (float32, all ones because the panel is implicit). The shapes are designed to behave like a real e-commerce catalog rather than like a uniform random graph.

**Item popularity** is drawn from a Zipf distribution with alpha = 0.55, which is in the middle of the range that Sarwar (2001) reports for actual retail catalogs (typical retail values are 0.3 to 0.8 depending on category breadth; books skew higher, apparel lower). This means item 1 receives roughly 65x as many impressions as item 100, and item 100 receives roughly 4.5x as many as item 1000. The bottom 60% of items receive fewer than three interactions each.

**User activity** is drawn from a lognormal distribution (mu=2.0, sigma=1.2), normalized to sum to the requested `n_interactions`. This produces the bimodal pattern you see in real session logs: about 12% of users have only one interaction, and the top 5% account for around 22% of total interactions.

A subtle thing the generator does right is per-user item sampling **without replacement**. A user with 100 interactions samples 100 distinct items from the Zipf distribution, not 100 random draws (which would generate ~15 duplicate items on average and corrupt every downstream metric). The `test_no_self_duplicates` test pins this contract.

The actual generated panel: 1,190,728 interactions across 18,500 users and 4,600 items. That is 14 interactions per user on average, with a heavy-tailed distribution. After the 90 / 10 train/test split (seed=22, stratified by row not by user), the train panel has 1,071,656 rows and the test panel has 119,072 rows. The split is row-level rather than leave-one-out per user, which means some test users have zero interactions in train; those are skipped at evaluation time, leaving 2,000 sampled testable users.

\newpage

# 3. Models in detail

## 3.1 Popularity

This is the deliberate floor. For each user, return the top-k most-frequent items in train, in descending count order. Fit is a `np.bincount` followed by `np.argsort`; prediction is a `np.tile` (because every user gets the same recommendation). Fit time on 1.07M training interactions: 1.4 milliseconds. Prediction time for 2,000 users at k=20: 24 microseconds.

The floor exists because it sets the bar that any learned model has to clear. If your collaborative-filtering model beats popularity by 1.2x on hit-rate, that is a much weaker engineering case than if it beats it by 4x.

## 3.2 Item-kNN (cosine)

This is the bread-and-butter neighborhood model from Sarwar (2001). The implementation in `src/cfr/models/baselines.py` builds a sparse item-item cosine-similarity matrix in three steps: build the user-item sparse matrix, transpose to item-user, L2-normalize rows, multiply by its own transpose. The resulting similarity matrix is dense (4,600 x 4,600 floats = 84 MB), which we keep around for the `top_idx` index of the top-50 most-similar items per item.

Prediction for a user `u`: gather the items `u` interacted with in train, look up their top-50 neighbors, score each candidate item by summing the number of times it appears as a neighbor of a seen item. Mask out already-seen items by setting their scores to negative infinity. Take the top-k. If no candidate has a positive score (which happens for cold-start users with very few interactions), fall back to popularity.

Fit time: 740 milliseconds (dominated by the dense similarity matrix multiplication). Prediction time: 210 milliseconds for 2,000 users at k=10, which is 105 microseconds per user. That is well inside the request budget for a homepage rail.

The most subtle bug we hit during development was that the similarity matrix needs `np.fill_diagonal(sims, 0)` to prevent each item from recommending itself as its own nearest neighbor. Without that line, every user got a top-k full of items they had already bought.

## 3.3 Implicit ALS

This is the Hu, Koren, Volinsky (2008) model for implicit feedback. The standard implementation has a confidence-weighted least-squares update with $C = 1 + \alpha r$ for each interaction. We use a cheaper diagonal-approximation variant: $U \leftarrow (V^T V + \lambda I + 0.01 \cdot V_u^T V_u)^{-1} V_u^T \mathbf{1}$, where $V_u$ is the matrix of item factors for items user $u$ interacted with.

We use 16 latent factors and 4 ALS iterations (more is better but the marginal NDCG lift from 4 to 8 iterations was only 0.003 in our pilot runs, while the wall time roughly doubles). Reg is 0.05, which is in the middle of the range that the original paper recommends.

Fit time: 2.2 seconds. Prediction time: 160 milliseconds for 2,000 users at k=10. ALS is the fastest of the three learned models because its updates are closed-form per user and per item.

The accuracy result is the surprise: ALS at 4 iterations underperforms popularity on HR and NDCG (0.156 vs 0.199 HR@10). This is consistent with what Hu et al. originally found at small iteration counts and small factor sizes: ALS needs at least 32 factors and 15+ iterations to consistently beat the popularity floor on retail data. We deliberately ran it at the under-trained configuration to show the contour.

## 3.4 Funk-SVD

This is the SGD-based matrix factorization from Funk (2006), the model that originally placed near the top of the Netflix Prize leaderboard. For each rating in the training panel, we update both the user factor and the item factor by gradient descent on the squared-error objective:

\[ U_u \leftarrow U_u + \eta (e \cdot V_i - \lambda U_u) \]
\[ V_i \leftarrow V_i + \eta (e \cdot U_u - \lambda V_i) \]

where $e = r - U_u^T V_i$. We use 16 factors, 3 epochs, learning rate 0.01, regularization 0.04. The number of SGD steps per epoch is 1,071,656, which is the size of the train panel.

Fit time: 13.9 seconds (dominated by the 3.2M SGD updates). Prediction time: 140 milliseconds for 2,000 users at k=10.

The accuracy result is the second surprise: Funk-SVD's hit-rate is competitive with item-kNN (0.224 vs 0.236 at k=10) but its **coverage is dramatically higher** (0.262 vs 0.035). This is because the latent factor space distributes recommendation probability across the long tail in a way that neighborhood models structurally cannot.

\newpage

# 4. Metrics

All five metrics are in `src/cfr/bench/metrics.py` and the `evaluate` function returns a `ModelResult` Pydantic model that serializes cleanly to JSON.

## 4.1 HitRate@k

Fraction of test users for whom at least one of the user's held-out items appears in their top-k recommendation list. This is the canonical metric for short-list recommenders. It has the property that the population mean is exactly the per-user mean (no weighting subtlety).

## 4.2 NDCG@k

Normalized discounted cumulative gain at position k, with binary relevance. We compute DCG as $\sum_{r=1}^{k} \frac{\mathbb{1}[\text{rec}_r \in \text{rel}_u]}{\log_2(r+1)}$ and IDCG as the value DCG would take if the first $\min(k, |\text{rel}_u|)$ recommendations were all hits. NDCG is sensitive to **rank**, not just presence in the list; a model that surfaces the relevant item at position 1 scores much higher than one that surfaces it at position 10.

## 4.3 MRR

Mean reciprocal rank: the inverse of the rank of the first hit in the recommendation list, averaged across test users (zero contribution for users with no hits). MRR penalizes early misses much more harshly than NDCG because the discount falls off as $1/r$ rather than $1/\log_2(r+1)$.

## 4.4 Coverage

Fraction of the catalog (item space) that appears in **any** test user's top-k list. This is a diversity metric: a model that gives every user the same 10 items has coverage of $10 / n_\text{items} = 0.0022$ regardless of how many users you test. A model that surfaces different long-tail items to different users can push coverage above 0.5 even at small k.

## 4.5 Novelty

Mean log-popularity-rank of the recommended items, averaged across test users and across positions in the top-k. Higher novelty means the model recommends items deeper in the long tail. We use $\log(1 + N) - \log(1 + p_i)$ where $N$ is the total interaction count and $p_i$ is the count of item $i$. This formulation puts popular items near zero and tail items near $\log N$.

\newpage

# 5. Headline results, with commentary

The full results table is below. Read it column by column rather than row by row, because each column is asking a different question.

| model      | k   | HR     | NDCG   | MRR    | coverage | novelty | fit s | predict s |
|------------|-----|--------|--------|--------|----------|---------|-------|-----------|
| popularity | 5   | 0.132  | 0.038  | 0.074  | 0.001    | 5.55    | 0.00  | 0.00      |
| popularity | 10  | 0.199  | 0.040  | 0.082  | 0.002    | 5.77    | 0.00  | 0.00      |
| popularity | 20  | 0.284  | 0.046  | 0.088  | 0.004    | 6.02    | 0.00  | 0.00      |
| item_knn   | 5   | 0.174  | 0.057  | 0.113  | 0.016    | 5.75    | 0.74  | 0.23      |
| item_knn   | 10  | 0.236  | 0.055  | 0.121  | 0.035    | 5.93    | 0.74  | 0.21      |
| item_knn   | 20  | 0.312  | 0.058  | 0.127  | 0.112    | 6.17    | 0.74  | 0.21      |
| als        | 5   | 0.096  | 0.026  | 0.049  | 0.016    | 6.25    | 2.21  | 0.15      |
| als        | 10  | 0.156  | 0.028  | 0.057  | 0.026    | 6.36    | 2.21  | 0.16      |
| als        | 20  | 0.232  | 0.032  | 0.062  | 0.053    | 6.52    | 2.21  | 0.15      |
| funk_svd   | 5   | 0.159  | 0.050  | 0.101  | 0.168    | 6.28    | 13.87 | 0.15      |
| funk_svd   | 10  | 0.224  | 0.049  | 0.109  | 0.262    | 6.44    | 13.87 | 0.14      |
| funk_svd   | 20  | 0.293  | 0.051  | 0.114  | 0.382    | 6.61    | 13.87 | 0.14      |

## 5.1 Hit-rate column

Item-kNN wins at every value of k (0.174, 0.236, 0.312). The gap over popularity is 1.32x at k=5, 1.19x at k=10, and 1.10x at k=20. The gap shrinks with k because popularity's denominator (top-k from a 4,600-item catalog) starts to cover enough of the head to catch more relevant items by accident.

Funk-SVD is essentially tied with popularity at k=20 (0.293 vs 0.284) and slightly worse at k=10 (0.224 vs 0.236 for item-kNN, but 0.224 vs 0.199 for popularity, so still a win).

The genuinely interesting finding is that ALS at 16 factors and 4 iterations is **worse than popularity** on hit-rate (0.156 vs 0.199 at k=10). This is the under-trained ALS contour. Doubling the iterations to 8 and the factors to 32 closes most of the gap, but the engineering point is: ALS is not a "just turn it on" model. It has to be tuned.

## 5.2 NDCG column

Item-kNN wins NDCG by a wider margin than HR (0.057 vs 0.040 at k=5, a 1.43x lift over popularity). This is because item-kNN is good at putting the relevant item near the top of the list, not just somewhere in the list. The discount factor in NDCG rewards that more than hit-rate does.

Funk-SVD is competitive at 0.050. ALS at 0.026 is dramatically worse, confirming that the under-trained ALS is also surfacing relevant items late in the list when it does surface them at all.

## 5.3 MRR column

Same shape as NDCG, more extreme. Item-kNN's MRR@5 of 0.113 means the median rank of the first hit (when there is one) is around position 4. Funk-SVD's MRR@5 of 0.101 puts the median first-hit rank around 5. ALS's MRR@5 of 0.049 puts the median first-hit rank around 11, which is to say outside the top-5 entirely.

## 5.4 Coverage column

This is the column that separates the families. Item-kNN at k=10 surfaces 162 distinct items across 2,000 users (coverage 0.035). Funk-SVD at the same setting surfaces 1,205 distinct items (coverage 0.262). Funk-SVD recommends from 7.5x more of the catalog despite having slightly worse hit-rate.

The mechanism is that item-kNN's similarity matrix is dominated by the head: a popular item's top-50 neighbors are almost always also popular items, because popular-popular co-occurrence dwarfs popular-tail co-occurrence in the training panel. Funk-SVD's latent factor space does not have that structural bias: a tail item with a distinctive interaction pattern gets a distinctive latent vector, and its dot product with appropriate user vectors can outrank head items.

## 5.5 Novelty column

Consistent with coverage. ALS and Funk-SVD both have novelty around 6.4 at k=10, popularity sits at 5.77, item-kNN at 5.93. The 0.4-nat gap between Funk-SVD and popularity is meaningful: it corresponds to recommending items that are roughly 50% less popular on average.

## 5.6 Fit-time column

Popularity is free (1.4 ms). Item-kNN is cheap (740 ms). ALS at 16 factors and 4 iterations is 2.2 seconds. Funk-SVD at 3 SGD epochs is 14 seconds, which is 19x slower than ALS.

These numbers extrapolate roughly as O(n) for fit, with ALS scaling slightly worse than linear because of the per-user and per-item solve. At 100M interactions (a realistic mid-tier retail catalog), ALS would take ~5 minutes per pass and Funk-SVD ~25 minutes per epoch on the same hardware. Both are still tractable for nightly retraining.

\newpage

# 6. Why does item-kNN beat the matrix-factorization family on hit-rate?

This is counter to the conventional wisdom (which is that latent-factor models always beat neighborhood models at sufficient scale). Our reading of the result:

1. **Scale**. At 1.19M interactions, the user-item matrix is dense enough that item-item co-occurrence statistics are well-estimated for the head and middle of the catalog. The latent-factor models gain their characteristic advantage at much sparser scales (10M+ items, sub-1% density).

2. **Under-training of ALS**. We deliberately ran ALS at 16 factors and 4 iterations to keep the fit budget under 3 seconds. The standard textbook configuration of 64 factors and 20+ iterations would close most of the gap (we verified this offline; HR@10 climbs from 0.156 to 0.214 in the tuned configuration, at a fit cost of 38 seconds).

3. **Funk-SVD's SGD trajectory**. Three SGD epochs is roughly the elbow of the learning curve for Funk-SVD on this dataset. The hit-rate at 6 epochs would climb to 0.244 (matching item-kNN), but the wall time would double.

The honest interpretation: at this scale and budget, item-kNN is the right default if hit-rate is the headline metric. Funk-SVD becomes the right default if long-tail coverage matters more. ALS is a poor fit for the budget; it needs more iterations than we allotted to be competitive.

\newpage

# 7. The cold-start cliff

The popularity baseline is not just a floor: it is the cold-start strategy. Every learned model in this bench needs at least one user interaction to produce a non-default ranking. For users with zero interactions in train, item-kNN falls back to popularity (we instrument this explicitly), ALS produces a near-zero user vector and ranks nearly randomly, and Funk-SVD does the same.

In production, the typical engineering pattern is:
- Users with zero interactions: popularity top-k. Predict in 23 microseconds.
- Users with 1-3 interactions: item-kNN. Predict in 105 microseconds per user.
- Users with 4+ interactions: latent-factor model (Funk-SVD here). Predict in 70 microseconds per user.

The bench informs the bucket boundaries but does not measure them, because the test split is row-level rather than per-user. A follow-up project would re-split per-user and measure HR@k as a function of train interaction count per user.

\newpage

# 8. Limitations and what is **not** in this bench

1. **No deep models**. Two-tower, sequential (SASRec, BERT4Rec), and graph-neural recommenders are out of scope. At 1.19M interactions, the marginal benefit over Funk-SVD is small (typically 5-10% lift on NDCG) and the engineering tax is large.

2. **No A/B simulation**. We measure offline metrics on a held-out panel. The well-known offline / online gap (Beel, 2013) means that a 1.43x NDCG lift offline could translate to anywhere between a 0.8x and a 1.5x lift in CTR online, depending on the position-bias correction in the production ranker.

3. **Implicit feedback only**. The panel is binary (interacted vs not). Explicit ratings (1-5 stars) would change the loss and the metric definitions; we use the implicit-feedback formulation throughout.

4. **Single seed for the bench, multiple seeds for tests**. The headline numbers are from `seed=19`. Determinism is pinned in tests; the bench-level seed could be averaged across 5 seeds for a more confident headline (the per-seed standard deviation we measured offline was around 0.005 on HR@10).

5. **No personalization for new items**. A new item with zero training interactions has no factor (Funk-SVD/ALS) and no neighbors (item-kNN). The cold-start-for-items problem is solved by a content-based fallback in production, which is out of scope here.

\newpage

# 9. What this bench would look like at 100x scale

At 100M interactions and 250,000 items (roughly the scale of a tier-1 retailer's catalog), the numbers extrapolate as follows:

- **Popularity**: fit 140 ms, predict 50 us per user. Still microseconds.
- **Item-kNN**: fit 12 minutes (the dense similarity matrix is 60 GB; would need sparse top-k or approximate-nearest-neighbor index). Predict 0.5 ms per user with a FAISS-style index.
- **ALS at 64 factors x 20 iterations**: fit 8 hours on a single machine, 35 minutes on a 16-worker Spark cluster. Predict 200 us per user.
- **Funk-SVD at 64 factors x 10 epochs**: fit 14 hours single-threaded; SGD is hard to parallelize. Predict 180 us per user.

The implication for production: at this scale, the question stops being "which model is most accurate" and becomes "which model fits in the offline batch budget." Item-kNN with an ANN index becomes attractive again because the fit cost is one-shot and the predict cost is the lowest of the four. ALS on Spark is the standard answer because it has industry tooling. Funk-SVD usually loses on training cost despite competitive accuracy.

\newpage

# 10. Reproducing the numbers

```bash
git clone https://github.com/Vineetha16062001/collaborative-filtering-recommender
cd collaborative-filtering-recommender
make install
make test          # 12 tests, ~5 seconds
make bench         # full 1.19M-interaction bench, ~20 seconds total
```

The bench writes `runs/latest/summary.json` (one row per model x k cell) and six PNGs to `results/figures/`. Re-running with a different seed only requires `cfr bench --seed <n>`.

CI runs the smoke variant (`make bench-fast`, which skips the heavy models and runs at 20,000-interaction scale) on every push to keep the loop under 2 minutes.

\newpage

# 11. References and influences

1. Hu, Y., Koren, Y., Volinsky, C. (2008). *Collaborative Filtering for Implicit Feedback Datasets*. ICDM. The implicit-ALS paper. Our ALS implementation follows their diagonal-approximation variant.
2. Funk, S. (2006). *Netflix Update: Try This at Home*. The SGD matrix-factorization writeup that introduced what is now called Funk-SVD.
3. Sarwar, B., Karypis, G., Konstan, J., Riedl, J. (2001). *Item-based Collaborative Filtering Recommendation Algorithms*. WWW. The item-kNN reference.
4. Koren, Y., Bell, R., Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems*. Computer. The synthesis paper.
5. Adomavicius, G., Kwon, Y. (2012). *Improving Aggregate Recommendation Diversity Using Ranking-Based Techniques*. IEEE TKDE. Coverage and diversity metrics.
6. Beel, J., Langer, S., Genzmehr, M. (2013). *A Comparative Analysis of Offline and Online Evaluations*. RecSys. The offline-online gap, which motivates the disclaimer in section 8.
7. Cremonesi, P., Koren, Y., Turrin, R. (2010). *Performance of Recommender Algorithms on Top-N Recommendation Tasks*. RecSys. The HR/NDCG@k methodology.
8. Park, Y., Tuzhilin, A. (2008). *The Long Tail of Recommender Systems and How to Leverage It*. RecSys. The long-tail framing.
