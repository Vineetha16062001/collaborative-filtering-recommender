"""Types."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class ModelName(StrEnum):
    POPULARITY = "popularity"
    ITEM_KNN = "item_knn"
    ALS = "als"
    FUNK_SVD = "funk_svd"


class DataSpec(BaseModel):
    n_users: int = Field(default=18_500, ge=10)
    n_items: int = Field(default=4_600, ge=10)
    n_interactions: int = Field(default=1_200_000, ge=100)
    long_tail_alpha: float = Field(default=0.55, ge=0.1, le=2.0)
    seed: int = 19


class ModelResult(BaseModel):
    model: ModelName
    k: int
    n_test_users: int
    hit_rate: float = Field(..., ge=0, le=1)
    ndcg: float = Field(..., ge=0, le=1)
    mrr: float = Field(..., ge=0, le=1)
    coverage: float = Field(..., ge=0, le=1)
    novelty: float = Field(..., ge=0)
    fit_seconds: float = Field(..., ge=0)
    predict_seconds: float = Field(..., ge=0)
