"""Score the saved models against what real people liked together.

Ground truth comes from the MovieLens ``latest-small`` ratings, which are keyed
to TMDB IDs: for a seed film, the relevant films are the 20 most often liked
(rated 4 or higher) by the same users.  The data is downloaded to
data/movielens/ on first use and is not committed; see
https://grouplens.org/datasets/movielens/ for its terms of use.

Seed films are split in two halves.  The hybrid model's settings were chosen on
the "tune" half, so the "held-out" numbers are the ones to quote.

Usage
-----
    python scripts/evaluate_movielens.py
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import ndcg_at_k, precision_at_k
from src.model_store import load_model, load_movies

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = ROOT / "data" / "movielens"
K = 10


def _download() -> Path:
    folder = DATA_DIR / "ml-latest-small"
    if not (folder / "ratings.csv").exists():
        print(f"Downloading {URL}")
        response = requests.get(URL, timeout=120)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(DATA_DIR)
    return folder


def _ground_truth(ids: np.ndarray) -> tuple[dict[int, list[int]], np.ndarray]:
    """Return {seed ID: relevant IDs} and each film's number of likes."""
    folder = _download()
    ratings = pd.read_csv(folder / "ratings.csv")
    links = pd.read_csv(folder / "links.csv").dropna(subset=["tmdbId"])
    likes = ratings[ratings["rating"] >= 4].merge(links[["movieId", "tmdbId"]], on="movieId")
    column = {int(movie_id): i for i, movie_id in enumerate(ids)}
    likes = likes[likes["tmdbId"].isin(column)]
    row = {user: i for i, user in enumerate(likes["userId"].unique())}

    matrix = np.zeros((len(row), len(ids)), dtype=np.float32)
    matrix[likes["userId"].map(row), likes["tmdbId"].astype(int).map(column)] = 1
    counts = matrix.sum(axis=0)
    together = matrix.T @ matrix
    scale = np.sqrt(np.outer(counts, counts))
    cosine = np.divide(together, scale, out=np.zeros_like(together), where=scale > 0)
    cosine[together < 3] = 0  # ignore coincidences
    np.fill_diagonal(cosine, 0)

    truth = {}
    for i in np.flatnonzero(counts >= 20):
        top = np.argsort(-cosine[i], kind="stable")[:20]
        top = top[cosine[i, top] > 0]
        if len(top) >= K:
            truth[int(ids[i])] = [int(ids[j]) for j in top]
    return truth, counts


def main() -> None:
    ids = load_movies()["id"].to_numpy()
    truth, likes = _ground_truth(ids)

    seeds = np.random.default_rng(0).permutation(sorted(truth)).tolist()
    halves = {"tune": seeds[: len(seeds) // 2], "held-out": seeds[len(seeds) // 2 :]}

    most_liked = [int(ids[i]) for i in np.argsort(-likes, kind="stable")[: K + 1]]
    hybrid, count = load_model(method="hybrid"), load_model(method="count")
    models = {
        "Hybrid (production)": lambda s: hybrid.recommend(s, K)["id"].tolist(),
        "CountVectorizer (baseline)": lambda s: count.recommend(s, K)["id"].tolist(),
        "Most liked films, no matching": lambda s: [i for i in most_liked if i != s][:K],
    }

    print(f"\n{len(truth)} seed films\n")
    print(f"{'Model':32s}{'Split':10s}{'P@10':>7s}{'NDCG@10':>9s}")
    for name, recommend in models.items():
        for split, members in halves.items():
            results = [(recommend(seed), truth[seed]) for seed in members]
            precision = np.mean([precision_at_k(r, t, K) for r, t in results])
            ndcg = np.mean([ndcg_at_k(r, t, K) for r, t in results])
            print(f"{name:32s}{split:10s}{precision:7.1%}{ndcg:9.1%}")


if __name__ == "__main__":
    main()
