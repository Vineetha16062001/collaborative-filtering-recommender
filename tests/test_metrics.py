"""Metric tests."""

from __future__ import annotations

import numpy as np

from cfr.bench.metrics import evaluate
from cfr.data.generate import InteractionPanel
from cfr.types import ModelName


def test_perfect_recs_get_hit_rate_one() -> None:
    test = InteractionPanel(
        users=np.array([0, 1], dtype="int32"),
        items=np.array([5, 7], dtype="int32"),
        ratings=np.array([1, 1], dtype="float32"),
        n_users=2,
        n_items=10,
    )
    recs = np.array([[5, 0, 0], [7, 0, 0]], dtype="int32")
    r = evaluate(
        recs,
        np.array([0, 1], dtype="int32"),
        test,
        k=3,
        n_items=10,
        item_popularity=np.ones(10),
        model=ModelName.POPULARITY,
        fit_s=0.0,
        predict_s=0.0,
    )
    assert r.hit_rate == 1.0


def test_zero_recs_get_zero_hit_rate() -> None:
    test = InteractionPanel(
        users=np.array([0], dtype="int32"),
        items=np.array([5], dtype="int32"),
        ratings=np.array([1], dtype="float32"),
        n_users=1,
        n_items=10,
    )
    recs = np.array([[1, 2, 3]], dtype="int32")
    r = evaluate(
        recs,
        np.array([0], dtype="int32"),
        test,
        k=3,
        n_items=10,
        item_popularity=np.ones(10),
        model=ModelName.POPULARITY,
        fit_s=0.0,
        predict_s=0.0,
    )
    assert r.hit_rate == 0.0
