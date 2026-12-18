"""Content-based movie recommendation engine for the TMDB 5000 dataset.

This module is responsible ONLY for model logic:
  - selecting a vectorization method (CountVectorizer or TfidfVectorizer)
  - fitting on the pre-processed tags produced by src.preprocessing
  - computing cosine similarity and keeping each movie's nearest neighbours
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
VectorizerMethod = Literal["count", "tfidf"]

# Maximum vocabulary size shared across both methods for consistency
MAX_FEATURES = 5000

# Neighbours kept per movie.  Storing only these (instead of the full n x n
# matrix) keeps the model a few MB, small enough to commit and deploy.
MAX_NEIGHBORS = 50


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
    method: VectorizerMethod = "count"

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_csv(
        cls,
        data_dir: str | Path = "data",
        method: VectorizerMethod = "count",
        weights: dict[str, int] | None = None,
    ) -> "MovieRecommender":
        """Build a recommender from the TMDB CSV files.

        Parameters
        ----------
        data_dir:
            Directory containing the TMDB CSV files.
        method:
            Vectorization method: ``"count"`` (CountVectorizer, default)
            or ``"tfidf"`` (TfidfVectorizer).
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
        method: VectorizerMethod = "count",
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
        method: VectorizerMethod = "count",
    ) -> "MovieRecommender":
        """Vectorize ``frame['tags']`` and keep the top neighbours per movie."""
        vectorizer = _build_vectorizer(method)
        vectors = vectorizer.fit_transform(frame["tags"])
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
