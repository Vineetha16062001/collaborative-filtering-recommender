"""Six chart families."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from cfr.types import ModelResult


def _save(fig: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def ndcg_bars(rows: list[ModelResult], out: Path) -> Path:
    models = sorted({r.model.value for r in rows})
    ks = sorted({r.k for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(models))
    w = 0.8 / max(1, len(ks))
    palette = plt.get_cmap("tab10")
    for i, k in enumerate(ks):
        ys = [next((r.ndcg for r in rows if r.model.value == m and r.k == k), 0) for m in models]
        ax.bar(x + i * w - w * (len(ks) - 1) / 2, ys, w, label=f"k={k}", color=palette(i))
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("NDCG@k")
    ax.set_title("NDCG@k by model")
    ax.legend()
    return _save(fig, out)


def hit_rate_lines(rows: list[ModelResult], out: Path) -> Path:
    models = sorted({r.model.value for r in rows})
    ks = sorted({r.k for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = plt.get_cmap("Dark2")
    for i, m in enumerate(models):
        ys = [next((r.hit_rate for r in rows if r.model.value == m and r.k == k), 0) for k in ks]
        ax.plot(ks, ys, marker="o", linewidth=2, label=m, color=palette(i))
    ax.set_xlabel("k")
    ax.set_ylabel("hit-rate@k")
    ax.set_xticks(ks)
    ax.set_title("Hit-rate by model across k")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, out)


def coverage_bars(rows: list[ModelResult], out: Path) -> Path:
    by_m: dict[str, float] = {}
    for r in rows:
        by_m.setdefault(r.model.value, 0)
        by_m[r.model.value] = max(by_m[r.model.value], r.coverage)
    models = sorted(by_m)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(models, [by_m[m] for m in models], color="#F38181")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("catalog coverage (best k)")
    ax.set_title("Item-catalog coverage by model")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def novelty_bars(rows: list[ModelResult], out: Path) -> Path:
    by_m: dict[str, list[float]] = {}
    for r in rows:
        by_m.setdefault(r.model.value, []).append(r.novelty)
    models = sorted(by_m)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(models, [np.mean(by_m[m]) for m in models], color="#3FC1C9")
    ax.set_ylabel("avg novelty (higher = more long-tail)")
    ax.set_title("Recommendation novelty by model")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def fit_time_bars(rows: list[ModelResult], out: Path) -> Path:
    by_m: dict[str, float] = {}
    for r in rows:
        by_m[r.model.value] = by_m.get(r.model.value, 0) + r.fit_seconds
    models = sorted(by_m)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(models, [by_m[m] for m in models], color="#FCE38A")
    ax.set_ylabel("total fit s (across k)")
    ax.set_title("Fit time per model")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def mrr_heatmap(rows: list[ModelResult], out: Path) -> Path:
    models = sorted({r.model.value for r in rows})
    ks = sorted({r.k for r in rows})
    mat = np.zeros((len(models), len(ks)))
    for i, m in enumerate(models):
        for j, k in enumerate(ks):
            v = next((r.mrr for r in rows if r.model.value == m and r.k == k), 0)
            mat[i, j] = v
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(mat, aspect="auto", cmap="cool")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title("MRR heatmap (model x k)")
    fig.colorbar(im, ax=ax)
    return _save(fig, out)
