# content-based-travel-recommender

[![CI](https://github.com/hamid-ahmadiasl/content-based-travel-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/hamid-ahmadiasl/content-based-travel-recommender/actions/workflows/ci.yml)

> Course project — Deep Learning (MSc), 2025/26 academic year (submitted June 2026): my content-based recommender module, re-implemented and extended.

A **content-based recommender for Google Local reviews (Nevada)**, rebuilt from scratch for this Deep Learning
course project on the public raw data, with my own cleaning, a proper train/test split and simple baselines.

Places are described by their Google Maps categories; each user is described by the places they liked;
a small neural network scores how well a place fits a user.

## Data preprocessing

Exploration notebook: [notebooks/01_preprocessing_eda.ipynb](notebooks/01_preprocessing_eda.ipynb).
Step counts: [reports/preprocessing_stats.json](reports/preprocessing_stats.json) (written by `python -m content_recommender.clean`).

| Step | Ratings | Users | Places | Why |
|---|---:|---:|---:|---|
| Raw Nevada 10-core reviews | 4,170,080 | 149,230 | 28,080 | starting point |
| Drop missing user / place / rating | 4,170,080 | 149,230 | 28,080 | a rating without a user or place cannot be used (none were missing) |
| Keep valid ratings 1–5 | 4,170,080 | 149,230 | 28,080 | guards against bad values (none found) |
| One rating per user/place, keep the latest | 4,122,188 | 149,230 | 28,080 | 47,892 repeat reviews; the latest one is the user's current opinion, and duplicates would count one opinion twice |
| Place has metadata and categories | 4,121,937 | 149,230 | 28,068 | the content model needs categories for every place |
| 5-core (users and places with ≥ 5 ratings) | 4,121,933 | 149,230 | 28,067 | a profile from 1–2 ratings is mostly noise, and every user should keep ratings in both train and test |

**Privacy.** Review text, reviewer names and Google user ids are dropped and users are re-numbered, because the model
only needs who-rated-what and the categories; the text would add personal content without helping this method.

![Cleaning funnel](reports/figures/funnel.png)

**What the cleaned data looks like.**

- Ratings are very positive: 59.2 % are 5 stars, 21.8 % 4, 10.4 % 3, 3.5 % 2, 5.0 % 1 (mean 4.27).
- The user × place matrix is 149,230 × 28,067 with density 0.098 % (99.9 % empty).
- Activity is long-tailed: a user has 6–895 ratings (median 17), a place 5–6,810 (median 44).
- Places have 2,396 distinct categories, 2.71 per place on average (median 2, max 11).
- Las Vegas has 61.4 % of all ratings; there are 216 cities, and 243 places have no city in their address.

![Rating distribution](reports/figures/rating_distribution.png)
![Ratings per user and per place](reports/figures/ratings_per_user_place.png)
![Top categories and categories per place](reports/figures/categories.png)

**Category features.** The vocabulary is the 50 most frequent categories (the 50th, "Ice cream shop", has 285 places).
Each place gets a 1 for every vocabulary category it has, plus an **Other** column when it has none, so 51 features.
There is no other frequency cutoff. These 50 categories cover 37.5 % of all category mentions; 54.9 % of places have
at least one of them and 45.1 % fall into Other, with 1.47 active features per place on average. This coarse
encoding is one reason the content model does not beat the place-average baseline (see Results).

## Method

1. **Cleaning** (`content_recommender.clean`) - from the raw Nevada files:
   drop rows with missing user/place/rating, keep ratings 1-5, keep one rating per (user, place) (the latest),
   keep places that have categories, then an iterative 5-core filter (each user and place has >= 5 ratings).
   Review text, reviewer names and the original user ids are dropped; users are re-indexed.
2. **Item features** - multi-hot vector over the 50 most frequent categories plus an "Other" column (51 features).
3. **Split** - random 80/20 split of rating rows (seed 42).
4. **User profile** - mean item vector of the places the user rated >= 4, **built from training ratings only**.
   During training the target place is left out of its own user's profile (leave-one-out), so the model never
   sees the answer inside its input.
5. **Model** - MLP on [user profile ; item vector]: 102 -> 64 -> 32 -> 1 (ReLU, sigmoid), trained with MSE on
   ratings scaled to [0, 1], Adam (lr 1e-3), batch 256, 10 epochs.
6. **Evaluation** - RMSE / MAE in stars on the test ratings, compared with a global-mean and a
   place-average-rating baseline.

## Results (re-run on CPU, 18 Dec 2026)

Data after cleaning: 4,121,933 ratings, 149,230 users, 28,067 places.
Test set: 823,751 ratings (798 more test ratings were skipped because their user had no liked place in training).

| Model | Test RMSE | Test MAE |
|---|---:|---:|
| Global mean rating | 1.103 | 0.869 |
| Place average rating | **1.062** | **0.814** |
| Content MLP (this repo) | 1.066 | 0.827 |

Training loss (MSE on scaled ratings) went 0.0727 -> 0.0708 over 10 epochs; the full run took about 2 minutes
on an 8-core CPU.

**Reading the result.** With categories alone, the content model is about as good as the place-average baseline,
not better. Categories say *what kind* of place it is, but not *how good* it is, which is most of what a star
rating measures. The model is still useful for ranking places of the right kind for a new or sparse user.

An earlier version built the profile including the target place (as in my original Deep Learning course project submission).
That gave a lower training loss (0.0664 -> 0.0546) but a much worse test RMSE (1.437), because the model
learned "this place is already in the profile -> high rating", which is never true for new places.
Leave-one-out fixes that gap.

## Known limitations / future work

- Only category features; no price, location, opening hours or review text.
- Random split, not time-based; a time-based split would be a stricter test.
- Users with no liked place in training (cold start) are not scored by the MLP.
- Rating prediction only; ranking metrics (precision@k, NDCG) would fit recommendation better.
- Ideas: add place quality features (avg rating, review count), ranking metrics, small-sample reliability
  (train on 1-100 % of users, several seeds), and SHAP explanations of category effects.

## How to run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is enough
pip install -e ".[dev]"
python scripts/download_data.py              # cleaned subset -> data/processed/ (see Data)
python -m content_recommender.train          # trains, prints metrics, writes outputs/
python scripts/demo.py --user 0              # quick demo: top-10 places for one user
pytest -q                                    # tests on a tiny synthetic sample
```

To rebuild the cleaned subset from the raw files instead:

```bash
mkdir -p data/raw && cd data/raw
curl -LO https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/review-Nevada_10.json.gz   # ~300 MB
curl -LO https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/meta-Nevada.json.gz        # ~11 MB
cd ../.. && python -m content_recommender.clean
```

## Data

Source: **Google Local Data (2021)**, UCSD (Tianyang Zhang, Jiacheng Li; McAuley lab):
https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/ - Nevada 10-core reviews
(`review-Nevada_10.json.gz`) and Nevada metadata (`meta-Nevada.json.gz`).

The cleaned subset is attached to this repo's GitHub Release
[`data-v1`](https://github.com/hamid-ahmadiasl/content-based-travel-recommender/releases/tag/data-v1).
It is a cleaned derivative for academic use only; please cite the original papers. While this repository is
private the download needs `gh` (logged in); once it is public, the files can be downloaded by anyone.
No data or model files are stored in git.

| File | Columns |
|---|---|
| `ratings.csv.gz` | `user_idx` (re-indexed, anonymous), `item_idx`, `rating` (1-5), `timestamp` (ms) |
| `items.csv.gz` | `item_idx`, `gmap_id`, `city`, `categories` (`|`-separated), `avg_rating`, `num_of_reviews` |

Please cite:

- Jiacheng Li, Jingbo Shang, Julian McAuley. *UCTopic: Unsupervised Contrastive Learning for Phrase
  Representations and Topic Mining.* ACL 2022.
- An Yan, Zhankui He, Jiacheng Li, Tianyang Zhang, Julian McAuley. *Personalized Showcases: Generating
  Multi-Modal Explanations for Recommendations.* SIGIR 2023.

## Repository layout

```text
src/content_recommender/
  clean.py    raw JSON -> anonymised ratings.csv.gz + items.csv.gz
  data.py     category features, split, user profiles
  model.py    MLPRecommender
  train.py    training, baselines, metrics (CLI)
  score.py    score / recommend places for one user
scripts/      download_data.py, demo.py
notebooks/    01_preprocessing_eda.ipynb (executed)
reports/      preprocessing_stats.json, figures/
tests/        pytest on synthetic data
```

## License

Code: MIT (see LICENSE). The data keeps the terms of the original dataset.
