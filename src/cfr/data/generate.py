"""Generate ~1.2M user-item interactions with a Zipf-tailed item popularity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cfr.types import DataSpec


@dataclass(frozen=True)
class InteractionPanel:
    users: np.ndarray  # (n,) int32
    items: np.ndarray  # (n,) int32
    ratings: np.ndarray  # (n,) float32 implicit (1 if interacted)
    n_users: int
    n_items: int


def generate(spec: DataSpec) -> InteractionPanel:
    rng = np.random.default_rng(spec.seed)
    # Item popularity: Zipf with alpha
    item_probs = 1.0 / np.power(np.arange(1, spec.n_items + 1), spec.long_tail_alpha)
    item_probs /= item_probs.sum()
    # User activity: lognormal
    user_activity = np.maximum(1, rng.lognormal(2.0, 1.2, size=spec.n_users)).astype("int32")
    user_activity = (user_activity * spec.n_interactions / user_activity.sum()).astype("int32")
    user_activity = np.maximum(1, user_activity)
    # Build the interaction list
    users_out: list[int] = []
    items_out: list[int] = []
    perm_items = np.arange(spec.n_items)
    for u in range(spec.n_users):
        n = int(user_activity[u])
        picks = rng.choice(perm_items, size=min(n, spec.n_items), p=item_probs, replace=False)
        users_out.extend([u] * len(picks))
        items_out.extend(picks.tolist())
    users_arr = np.array(users_out, dtype="int32")
    items_arr = np.array(items_out, dtype="int32")
    ratings = np.ones(len(users_arr), dtype="float32")
    return InteractionPanel(
        users=users_arr,
        items=items_arr,
        ratings=ratings,
        n_users=spec.n_users,
        n_items=spec.n_items,
    )


def train_test_split(
    panel: InteractionPanel, test_frac: float = 0.10, seed: int = 23
) -> tuple[InteractionPanel, InteractionPanel]:
    rng = np.random.default_rng(seed)
    n = len(panel.users)
    is_test = rng.random(n) < test_frac
    return (
        InteractionPanel(
            users=panel.users[~is_test],
            items=panel.items[~is_test],
            ratings=panel.ratings[~is_test],
            n_users=panel.n_users,
            n_items=panel.n_items,
        ),
        InteractionPanel(
            users=panel.users[is_test],
            items=panel.items[is_test],
            ratings=panel.ratings[is_test],
            n_users=panel.n_users,
            n_items=panel.n_items,
        ),
    )
