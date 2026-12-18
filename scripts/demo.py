"""Small end-to-end demo: train briefly, then show top places for one user."""
import argparse
from pathlib import Path

import pandas as pd

from content_recommender.data import prepare
from content_recommender.score import recommend
from content_recommender.train import evaluate, train_mlp

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--user", type=int, default=0)
a = ap.parse_args()
ratings = pd.read_csv(Path(a.data) / "ratings.csv.gz")
items = pd.read_csv(Path(a.data) / "items.csv.gz")
d = prepare(ratings, items)
model, _ = train_mlp(d, epochs=a.epochs)
print(evaluate(d, model))
print(recommend(a.user, d, model, items)[["gmap_id", "city", "categories", "content_score"]].to_string(index=False))
