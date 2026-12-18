"""Features, train/test split and user profiles."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PreparedData:
    train: pd.DataFrame          # user_idx, item_idx, rating
    test: pd.DataFrame
    item_vectors: np.ndarray     # (n_items, n_features) multi-hot categories
    user_vectors: np.ndarray     # (n_users, n_features) mean of liked train items
    has_profile: np.ndarray      # (n_users,) bool
    feature_names: list[str]
    like_counts: np.ndarray      # (n_users,) number of liked train items
    like_threshold: int = 4


def category_features(items: pd.DataFrame, top_k: int = 50) -> tuple[np.ndarray, list[str]]:
    """Multi-hot vectors over the top_k most frequent categories plus an 'Other' column."""
    cats = items.sort_values("item_idx")["categories"].fillna("").str.split("|")
    counts = pd.Series([c for cs in cats for c in cs if c]).value_counts()
    vocab = counts.index[:top_k].tolist()
    pos = {c: i for i, c in enumerate(vocab)}
    X = np.zeros((len(cats), len(vocab) + 1), dtype=np.float32)
    for r, cs in enumerate(cats):
        hit = False
        for c in cs:
            if c in pos:
                X[r, pos[c]] = 1.0; hit = True
        if not hit:
            X[r, -1] = 1.0
    return X, vocab + ["Other"]


def split_ratings(ratings: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Random 80/20 split of rating rows."""
    rng = np.random.default_rng(seed)
    mask = rng.random(len(ratings)) < test_size
    return ratings[~mask].reset_index(drop=True), ratings[mask].reset_index(drop=True)


def build_user_profiles(train: pd.DataFrame, item_vectors: np.ndarray, n_users: int, like_threshold: int = 4):
    """User profile = mean category vector of the places the user rated >= like_threshold (train only)."""
    liked = train[train["rating"] >= like_threshold]
    sums = np.zeros((n_users, item_vectors.shape[1]), dtype=np.float32)
    np.add.at(sums, liked["user_idx"].to_numpy(), item_vectors[liked["item_idx"].to_numpy()])
    cnt = np.bincount(liked["user_idx"].to_numpy(), minlength=n_users).astype(np.float32)
    has = cnt > 0
    sums[has] /= cnt[has, None]
    return sums, has, cnt


def prepare(ratings: pd.DataFrame, items: pd.DataFrame, top_k: int = 50, test_size: float = 0.2,
            seed: int = 42, like_threshold: int = 4) -> PreparedData:
    item_vectors, names = category_features(items, top_k)
    train, test = split_ratings(ratings, test_size, seed)
    n_users = int(ratings["user_idx"].max()) + 1
    user_vectors, has, cnt = build_user_profiles(train, item_vectors, n_users, like_threshold)
    return PreparedData(train, test, item_vectors, user_vectors, has, names, cnt, like_threshold)
