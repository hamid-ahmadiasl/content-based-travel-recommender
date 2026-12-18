"""MLP that scores a (user profile, item vector) pair."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPRecommender(nn.Module):
    """[user_vec ; item_vec] -> 64 -> 32 -> 1 (sigmoid). Output is the rating rescaled to [0, 1]."""

    def __init__(self, n_features: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2 * n_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def to_unit(rating):
    """1..5 -> 0..1"""
    return (rating - 1.0) / 4.0


def to_rating(score):
    """0..1 -> 1..5"""
    return score * 4.0 + 1.0
