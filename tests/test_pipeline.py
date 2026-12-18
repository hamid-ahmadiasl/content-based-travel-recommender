import numpy as np
import pandas as pd

from content_recommender.clean import city_from_address, clean
from content_recommender.data import build_user_profiles, category_features, prepare
from content_recommender.score import content_scores, recommend
from content_recommender.train import evaluate, train_mlp


def test_category_features_multi_hot(synthetic):
    _, items = synthetic
    X, names = category_features(items, top_k=3)
    assert X.shape == (10, 4) and names[-1] == "Other"
    assert set(np.unique(X)) <= {0.0, 1.0}
    assert (X.sum(1) >= 1).all()


def test_profiles_use_only_liked_train_items():
    train = pd.DataFrame({"user_idx": [0, 0, 1], "item_idx": [0, 1, 1], "rating": [5, 2, 3]})
    iv = np.eye(2, dtype=np.float32)
    uv, has, _ = build_user_profiles(train, iv, n_users=2)
    assert np.allclose(uv[0], [1, 0]) and has.tolist() == [True, False]


def test_split_has_no_overlap(synthetic):
    d = prepare(*synthetic, top_k=4)
    a = set(map(tuple, d.train[["user_idx", "item_idx"]].values))
    b = set(map(tuple, d.test[["user_idx", "item_idx"]].values))
    assert not a & b


def test_train_evaluate_score(synthetic):
    ratings, items = synthetic
    d = prepare(ratings, items, top_k=4)
    model, losses = train_mlp(d, epochs=2, batch_size=8, log=lambda *_: None)
    assert len(losses) == 2 and all(np.isfinite(losses))
    res = evaluate(d, model)
    assert {"global_mean", "place_average", "content_mlp"} <= res.keys()
    s = content_scores(int(np.flatnonzero(d.has_profile)[0]), d, model)
    assert len(s) == 10 and s.content_score.between(0, 1).all()
    assert len(recommend(0, d, model, items, k=3)) <= 3


def test_clean_anonymises_and_dedupes():
    reviews = pd.DataFrame({"user_id": ["u1", "u1", "u2", None], "gmap_id": ["g1", "g1", "g1", "g1"],
                            "rating": [3, 5, 4, 2], "time": [1, 2, 3, 4]})
    meta = pd.DataFrame({"gmap_id": ["g1"], "address": ["X, 1 Main St, Reno, NV 89501"],
                         "category": [["Cafe"]], "avg_rating": [4.0], "num_of_reviews": [10]})
    r, it = clean(reviews, meta, min_user=1, min_item=1)
    assert len(r) == 2 and r.loc[r.user_idx == 0, "rating"].item() == 5
    assert "user_id" not in r.columns and it.city.item() == "Reno"
    assert city_from_address(None) is None


def test_leave_one_out_removes_own_item():
    from content_recommender.data import PreparedData
    from content_recommender.train import pair_features
    iv = np.eye(2, dtype=np.float32)
    train = pd.DataFrame({"user_idx": [0, 0], "item_idx": [0, 1], "rating": [5, 5]})
    uv, has, cnt = build_user_profiles(train, iv, 1)
    d = PreparedData(train, train, iv, uv, has, ["a", "b"], cnt)
    X = pair_features(d, train, leave_one_out=True).numpy()
    assert np.allclose(X[0, :2], [0, 1]) and np.allclose(X[1, :2], [1, 0])


def test_clean_step_counts():
    reviews = pd.DataFrame({"user_id": ["u1", "u1", "u2", None, "u3"], "gmap_id": ["g1", "g1", "g1", "g1", "g2"],
                            "rating": [3, 5, 4, 2, 9], "time": [1, 2, 3, 4, 5]})
    meta = pd.DataFrame({"gmap_id": ["g1"], "address": ["X, Reno, NV 1"], "category": [["Cafe"]],
                         "avg_rating": [4.0], "num_of_reviews": [10]})
    stats = []
    clean(reviews, meta, min_user=1, min_item=1, stats=stats)
    assert [s["ratings"] for s in stats] == [5, 4, 3, 2, 2, 2]
    assert stats[-1]["users"] == 2 and stats[-1]["items"] == 1
