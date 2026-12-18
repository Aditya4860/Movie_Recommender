"""Content-based movie recommendation engine for the TMDB 5000 dataset.

This module is responsible ONLY for model logic:
  - "hybrid" (production): TF-IDF similarity per metadata field, combined with
    weights, then ranked with a mild preference for well-rated films from a
    similar era
  - "count" / "tfidf" (baselines): one bag of words over the weighted tags
  - keeping each movie's nearest neighbours
  - returning ranked recommendations

All feature engineering lives in src/preprocessing.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import build_feature_frame, build_features


# Supported vectorization methods
VectorizerMethod = Literal["hybrid", "count", "tfidf"]

# Maximum vocabulary size shared across both methods for consistency
MAX_FEATURES = 5000

# Neighbours kept per movie.  Storing only these (instead of the full n x n
# matrix) keeps the model a few MB, small enough to commit and deploy.
MAX_NEIGHBORS = 50

# Hybrid model settings, chosen on half of the MovieLens benchmark films and
# checked on the other half (see scripts/evaluate_movielens.py).
FIELD_WEIGHTS: dict[str, float] = {
    "overview": 1.0,
    "genres": 1.0,
    "keywords": 1.0,
    "keyword_words": 0.5,
    "lead_cast": 1.5,  # top 3 billed
    "cast": 1.5,  # top 6 billed
    "directors": 1.0,
    "writers": 1.0,
    "companies": 1.5,
}
_TEXT_FIELDS = {"overview", "keyword_words"}
# The best-rated film gets at most (1 + floor) / floor = 3x the boost of the
# worst.  Larger values score higher on MovieLens but recommend famous films
# that have little to do with the one picked.
QUALITY_FLOOR = 0.5
ERA_SCALE_YEARS = 30.0
_PRIOR_VOTES = 300


def _field_similarity(values: pd.Series, is_text: bool) -> np.ndarray | None:
    """TF-IDF cosine similarity for one field, or None if it is empty."""
    if is_text:
        vectorizer = TfidfVectorizer(
            stop_words="english", sublinear_tf=True, min_df=2 if len(values) > 100 else 1
        )
    else:  # each list item (a person, keyword, studio...) is one token
        vectorizer = TfidfVectorizer(analyzer=lambda items: items)
    try:
        vectors = vectorizer.fit_transform(values)
    except ValueError:  # empty vocabulary
        return None
    return (vectors @ vectors.T).toarray().astype(np.float32)


def _hybrid_scores(frame: pd.DataFrame) -> np.ndarray:
    """Score every pair of movies in [0, 1]; row = seed, column = candidate."""
    scores = np.zeros((len(frame), len(frame)), dtype=np.float32)
    for name, weight in FIELD_WEIGHTS.items():
        field_scores = _field_similarity(frame[name], name in _TEXT_FIELDS)
        if field_scores is not None:
            scores += weight * field_scores
    scores /= sum(FIELD_WEIGHTS.values())

    # Both factors only scale the content score, so a film with nothing in
    # common with the seed stays at zero however good it is.
    votes = frame["vote_count"].to_numpy(dtype=np.float32)
    rating = frame["vote_average"].to_numpy(dtype=np.float32)
    shrunk = (votes * rating + _PRIOR_VOTES * rating.mean()) / (votes + _PRIOR_VOTES)
    quality = np.clip((shrunk - 5.0) / 3.5, 0.0, 1.0)
    scores *= (QUALITY_FLOOR + quality) / (QUALITY_FLOOR + 1.0)

    year = frame["year"].astype(float)
    year = year.fillna(year.median()).fillna(0).to_numpy(dtype=np.float32)
    scores *= np.exp(-np.abs(year[:, None] - year[None, :]) / ERA_SCALE_YEARS)
    return scores


def _build_vectorizer(method: VectorizerMethod):
    """Return a configured, unfitted vectorizer for the requested method."""
    common_kwargs = dict(stop_words="english", max_features=MAX_FEATURES)
    if method == "tfidf":
        return TfidfVectorizer(**common_kwargs)
    # Default / "count"
    return CountVectorizer(**common_kwargs)


@dataclass
class MovieRecommender:
    """Fit and query a cosine-similarity recommender.

    Attributes
    ----------
    movies:
        DataFrame with columns [id, title, genres, tags] — one row per movie.
    neighbors:
        int32 array (n_movies × k): row positions of the most similar movies,
        best first, never including the movie itself.
    scores:
        float32 array (n_movies × k): the matching cosine similarities.
    method:
        The vectorization method used to build this instance.
    """

    movies: pd.DataFrame
    neighbors: np.ndarray
    scores: np.ndarray
    method: VectorizerMethod = "hybrid"

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_csv(
        cls,
        data_dir: str | Path = "data",
        method: VectorizerMethod = "hybrid",
        weights: dict[str, int] | None = None,
    ) -> "MovieRecommender":
        """Build a recommender from the TMDB CSV files.

        Parameters
        ----------
        data_dir:
            Directory containing the TMDB CSV files.
        method:
            ``"hybrid"`` (default, production), or the ``"count"`` / ``"tfidf"``
            bag-of-words baselines.
        weights:
            Per-field importance weights passed through to preprocessing.
            Keys: overview, genres, keywords, cast, director.
            See ``src.preprocessing.DEFAULT_WEIGHTS`` for defaults.
        """
        frame = build_feature_frame(data_dir=data_dir, weights=weights)
        return cls._fit(frame, method=method)

    @classmethod
    def from_frames(
        cls,
        movies: pd.DataFrame,
        credits: pd.DataFrame,
        method: VectorizerMethod = "hybrid",
        weights: dict[str, int] | None = None,
    ) -> "MovieRecommender":
        """Build a recommender from already-loaded DataFrames (mainly for tests)."""
        frame = build_features(movies, credits, weights=weights)
        return cls._fit(frame, method=method)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @classmethod
    def _fit(
        cls,
        frame: pd.DataFrame,
        method: VectorizerMethod = "hybrid",
    ) -> "MovieRecommender":
        """Score every pair of movies and keep the top neighbours per movie."""
        if method == "hybrid":
            sim = _hybrid_scores(frame)
        else:
            vectors = _build_vectorizer(method).fit_transform(frame["tags"])
            sim = cosine_similarity(vectors).astype(np.float32)
        np.fill_diagonal(sim, -1.0)  # a movie must never recommend itself

        k = min(MAX_NEIGHBORS, len(frame) - 1)
        neighbors = np.argsort(-sim, axis=1, kind="stable")[:, :k].astype(np.int32)
        scores = np.take_along_axis(sim, neighbors, axis=1)
        return cls(movies=frame, neighbors=neighbors, scores=scores, method=method)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def titles(self) -> list[str]:
        """Sorted list of all movie titles in the corpus."""
        return self.movies["title"].sort_values().tolist()

    def recommend(self, movie_id: int, count: int = 5) -> pd.DataFrame:
        """Return the top-N most similar movies for a given TMDB movie ID.

        Parameters
        ----------
        movie_id:
            The TMDB integer ID of the seed movie.
        count:
            Number of recommendations to return (at most ``MAX_NEIGHBORS``).

        Returns
        -------
        DataFrame with columns [id (int), similarity (float)].
        Titles can be joined from ``self.movies`` via the ``id`` column.
        """
        matches = self.movies.index[self.movies["id"] == movie_id].tolist()
        if not matches:
            raise ValueError(f"Movie ID '{movie_id}' was not found in the dataset.")

        idx = matches[0]
        count = max(count, 0)
        top = self.neighbors[idx][:count]
        return pd.DataFrame(
            {
                "id": [int(i) for i in self.movies["id"].to_numpy()[top]],
                "similarity": [
                    round(float(score) * 100, 1) for score in self.scores[idx][:count]
                ],
            }
        )
