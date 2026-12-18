"""Clean the raw Google Local Nevada files into a small, anonymised subset.

Input (from the UCSD Google Local 2021 dataset page):
    review-Nevada_10.json.gz  (10-core reviews, JSON lines)
    meta-Nevada.json.gz       (business metadata, JSON lines)

Output:
    ratings.csv.gz  user_idx, item_idx, rating, timestamp
    items.csv.gz    item_idx, gmap_id, city, categories ("|"-separated), avg_rating, num_of_reviews

Review text, reviewer names and original user ids are dropped; users are re-indexed.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd


def read_jsonl_gz(path: str | Path, fields: list[str]) -> pd.DataFrame:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            rows.append({k: rec.get(k) for k in fields})
    return pd.DataFrame(rows, columns=fields)


def city_from_address(address: str | None) -> str | None:
    """'Name, 123 Street, Las Vegas, NV 89109' -> 'Las Vegas'."""
    if not isinstance(address, str):
        return None
    parts = [p.strip() for p in address.split(",")]
    for i, p in enumerate(parts):
        if p.startswith("NV") and i > 0:
            return parts[i - 1]
    return None


def k_core(ratings: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    """Iteratively drop users/items with too few ratings."""
    while True:
        n = len(ratings)
        uc = ratings["user_id"].map(ratings["user_id"].value_counts())
        ic = ratings["gmap_id"].map(ratings["gmap_id"].value_counts())
        ratings = ratings[(uc >= min_user) & (ic >= min_item)]
        if len(ratings) == n:
            return ratings


def step_counts(step: str, df: pd.DataFrame) -> dict:
    """Rows, distinct users and distinct places after one cleaning step."""
    return {"step": step, "ratings": int(len(df)), "users": int(df["user_id"].nunique()),
            "items": int(df["gmap_id"].nunique())}


def clean(reviews: pd.DataFrame, meta: pd.DataFrame, min_user: int = 5, min_item: int = 5,
          stats: list | None = None):
    """Return (ratings, items). If a list is passed as stats, per-step counts are appended to it."""
    stats = [] if stats is None else stats
    stats.append(step_counts("raw reviews", reviews))
    reviews = reviews.dropna(subset=["user_id", "gmap_id", "rating"]).copy()
    stats.append(step_counts("drop missing user/place/rating", reviews))
    reviews["rating"] = reviews["rating"].astype(int)
    reviews = reviews[reviews["rating"].between(1, 5)]
    stats.append(step_counts("valid ratings 1-5", reviews))
    # one rating per (user, place): keep the latest
    reviews = reviews.sort_values("time").drop_duplicates(["user_id", "gmap_id"], keep="last")
    stats.append(step_counts("dedupe: latest per user/place", reviews))

    meta = meta.dropna(subset=["gmap_id", "category"]).drop_duplicates("gmap_id").copy()
    meta["categories"] = meta["category"].apply(lambda c: "|".join(sorted({str(x).strip() for x in c if x})))
    meta = meta[meta["categories"] != ""]
    meta["city"] = meta["address"].apply(city_from_address)

    reviews = reviews[reviews["gmap_id"].isin(meta["gmap_id"])]
    stats.append(step_counts("place has metadata + categories", reviews))
    reviews = k_core(reviews, min_user, min_item)
    stats.append(step_counts("k-core (users >= %d, places >= %d)" % (min_user, min_item), reviews))

    items = meta[meta["gmap_id"].isin(reviews["gmap_id"])].sort_values("gmap_id").reset_index(drop=True)
    items["item_idx"] = range(len(items))
    users = pd.Index(sorted(reviews["user_id"].unique()))
    ratings = pd.DataFrame({
        "user_idx": users.get_indexer(reviews["user_id"]),
        "item_idx": reviews["gmap_id"].map(dict(zip(items["gmap_id"], items["item_idx"]))).values,
        "rating": reviews["rating"].values,
        "timestamp": reviews["time"].values,
    }).sort_values(["user_idx", "timestamp"]).reset_index(drop=True)
    items = items[["item_idx", "gmap_id", "city", "categories", "avg_rating", "num_of_reviews"]]
    return ratings, items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews", default="data/raw/review-Nevada_10.json.gz")
    ap.add_argument("--meta", default="data/raw/meta-Nevada.json.gz")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--stats", default="reports/preprocessing_stats.json")
    ap.add_argument("--min-user", type=int, default=5)
    ap.add_argument("--min-item", type=int, default=5)
    a = ap.parse_args()
    reviews = read_jsonl_gz(a.reviews, ["user_id", "gmap_id", "rating", "time"])
    meta = read_jsonl_gz(a.meta, ["gmap_id", "address", "category", "avg_rating", "num_of_reviews"])
    stats: list = []
    ratings, items = clean(reviews, meta, a.min_user, a.min_item, stats)
    for st in stats:
        print("{:<40} ratings {:>10,}  users {:>8,}  places {:>7,}".format(st["step"], st["ratings"], st["users"], st["items"]))
    Path(a.stats).parent.mkdir(parents=True, exist_ok=True)
    Path(a.stats).write_text(json.dumps(stats, indent=2))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(out / "ratings.csv.gz", index=False)
    items.to_csv(out / "items.csv.gz", index=False)
    print(f"raw reviews {len(reviews):,} -> ratings {len(ratings):,}, users {ratings.user_idx.nunique():,}, items {len(items):,}")


if __name__ == "__main__":
    main()
