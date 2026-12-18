"""Score all places for one user and print a top list."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .data import PreparedData
from .model import MLPRecommender


@torch.no_grad()
def content_scores(user_idx: int, d: PreparedData, model: MLPRecommender) -> pd.DataFrame:
    """Score in [0, 1] for every item. Users without a profile get a neutral 0.5."""
    n = d.item_vectors.shape[0]
    if not d.has_profile[user_idx]:
        return pd.DataFrame({"item_idx": np.arange(n), "content_score": 0.5})
    u = np.repeat(d.user_vectors[user_idx][None, :], n, axis=0)
    x = torch.from_numpy(np.concatenate([u, d.item_vectors], axis=1))
    model.eval()
    return pd.DataFrame({"item_idx": np.arange(n), "content_score": model(x).numpy().ravel()})


def recommend(user_idx: int, d: PreparedData, model: MLPRecommender, items: pd.DataFrame,
              k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
    s = content_scores(user_idx, d, model).merge(items, on="item_idx")
    if exclude_seen:
        seen = set(d.train.loc[d.train.user_idx == user_idx, "item_idx"])
        s = s[~s.item_idx.isin(seen)]
    return s.sort_values("content_score", ascending=False).head(k)
