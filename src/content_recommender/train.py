"""Train the content MLP and compare it with simple baselines."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import PreparedData, prepare
from .model import MLPRecommender, to_rating, to_unit


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def pair_features(d: PreparedData, df: pd.DataFrame, leave_one_out: bool = False) -> torch.Tensor:
    """[user profile ; item vector] per row.

    leave_one_out=True (used for training rows): if the row's own item is in the user's
    liked set, remove it from the profile, so the model never sees the target item inside
    the profile. Rows whose user then has no other liked item get an all-zero profile.
    """
    users = df["user_idx"].to_numpy()
    u = d.user_vectors[users].copy()
    i = d.item_vectors[df["item_idx"].to_numpy()]
    if leave_one_out:
        own = df["rating"].to_numpy() >= d.like_threshold
        c = d.like_counts[users][own][:, None]
        sums = u[own] * c - i[own]
        u[own] = np.where(c > 1, sums / np.maximum(c - 1, 1), 0.0)
    return torch.from_numpy(np.concatenate([u, i], axis=1))


def rmse_mae(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = p - y
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))}


def train_mlp(d: PreparedData, epochs: int = 10, batch_size: int = 256, lr: float = 1e-3,
              seed: int = 42, log=print, loo: bool = True) -> tuple[MLPRecommender, list[float]]:
    """Train on train ratings of users that have a profile. MSE on ratings scaled to [0, 1]."""
    set_seed(seed)
    tr = d.train[d.has_profile[d.train["user_idx"].to_numpy()]]
    X = pair_features(d, tr, leave_one_out=loo)
    y = torch.from_numpy(to_unit(tr["rating"].to_numpy(np.float32))).view(-1, 1)
    model = MLPRecommender(d.item_vectors.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses = []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(X)); total = 0.0; nb = 0
        for s in range(0, len(X), batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(); loss = loss_fn(model(X[idx]), y[idx]); loss.backward(); opt.step()
            total += loss.item(); nb += 1
        losses.append(total / nb)
        log(f"epoch {ep + 1}/{epochs}  train MSE (scaled) {losses[-1]:.4f}")
    return model, losses


@torch.no_grad()
def evaluate(d: PreparedData, model: MLPRecommender) -> dict:
    """Test RMSE/MAE (1-5 stars) for the MLP and two baselines, on test rows of users with a train profile."""
    te = d.test[d.has_profile[d.test["user_idx"].to_numpy()]]
    y = te["rating"].to_numpy(np.float64)
    model.eval()
    p_mlp = to_rating(model(pair_features(d, te)).numpy().ravel())
    gmean = d.train["rating"].mean()
    item_mean = d.train.groupby("item_idx")["rating"].mean()
    p_item = te["item_idx"].map(item_mean).fillna(gmean).to_numpy()
    return {
        "n_test": int(len(te)),
        "n_test_dropped_no_profile": int(len(d.test) - len(te)),
        "global_mean": rmse_mae(y, np.full_like(y, gmean)),
        "place_average": rmse_mae(y, p_item),
        "content_mlp": rmse_mae(y, p_mlp),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate the content-based MLP.")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-loo", action="store_true", help="train with the target item inside the profile (leaky)")
    a = ap.parse_args()
    t0 = time.time()
    ratings = pd.read_csv(Path(a.data) / "ratings.csv.gz")
    items = pd.read_csv(Path(a.data) / "items.csv.gz")
    d = prepare(ratings, items, top_k=a.top_k, seed=a.seed)
    model, losses = train_mlp(d, a.epochs, a.batch_size, a.lr, a.seed, loo=not a.no_loo)
    res = evaluate(d, model)
    res["train_losses"] = losses
    res["leave_one_out"] = not a.no_loo
    res["seconds"] = round(time.time() - t0, 1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "content_mlp.pth")
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "train_losses"}, indent=2))


if __name__ == "__main__":
    main()
