import numpy as np
import pandas as pd
import pytest

CATS = ["Restaurant", "Cafe", "Park", "Museum", "Bar", "Hiking area"]


@pytest.fixture
def synthetic():
    """SYNTHETIC data only: 12 users, 10 places, ~60 ratings."""
    rng = np.random.default_rng(0)
    items = pd.DataFrame({
        "item_idx": range(10),
        "gmap_id": [f"synthetic:{i}" for i in range(10)],
        "city": ["Las Vegas", "Reno"] * 5,
        "categories": ["|".join(rng.choice(CATS, size=2, replace=False)) for _ in range(10)],
        "avg_rating": rng.uniform(3, 5, 10).round(1),
        "num_of_reviews": rng.integers(5, 50, 10),
    })
    rows = [(u, i, int(rng.integers(1, 6)), 1600000000000 + u * 1000 + i)
            for u in range(12) for i in rng.choice(10, size=5, replace=False)]
    ratings = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "timestamp"])
    return ratings, items
