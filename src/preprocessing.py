"""Reusable preprocessing pipeline for the CineMatch recommendation engine.

This module is responsible for ALL feature engineering:
  - loading / merging the TMDB movies and credits datasets
  - parsing JSON-like metadata columns (genres, keywords, cast, crew)
  - extracting structured fields (genre names, keywords, top cast, director)
  - handling missing values
  - constructing the final weighted 'tags' string used by vectorizers

recommender.py imports build_feature_frame() from here and has NO
direct knowledge of the dataset schema.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import load_base_datasets, parse_json_list


# ---------------------------------------------------------------------------
# Default per-field weights.
# A weight of N causes the token to be repeated N times in the tags string,
# giving it proportionally more influence in the bag-of-words / TF-IDF space.
#
# Rationale:
#   - overview text is long (~30–60 words) and full of common verbs/nouns.
#     Keeping its weight at 1 avoids it overwhelming the structured signals.
#   - genres, keywords, cast, director are short but highly discriminative.
#     Boosting them ensures the structured metadata drives similarity.
# These defaults will be systematically evaluated and tuned in the next phase.
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS: dict[str, int] = {
    "overview": 1,
    "genres": 3,
    "keywords": 3,
    "cast": 2,
    "director": 3,
}


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _extract_names(value: object, limit: int | None = None) -> list[str]:
    """Extract 'name' fields from a JSON-list column value.

    Spaces are removed from each name so that multi-word names (e.g.
    'Science Fiction', 'Christopher Nolan') become a single token and are
    not fragmented by the vectorizer.
    """
    items = parse_json_list(value)
    names = [item.get("name", "") for item in items if isinstance(item, dict)]
    names = [n.replace(" ", "") for n in names if n]
    return names[:limit] if limit is not None else names


_WRITER_JOBS = {"Writer", "Screenplay", "Novel", "Characters", "Story"}


def _extract_crew(crew_value: object, jobs: set[str]) -> list[str]:
    """Return the distinct names of everyone holding one of ``jobs``."""
    return list(
        dict.fromkeys(
            str(person["name"]).replace(" ", "")
            for person in parse_json_list(crew_value)
            if isinstance(person, dict) and person.get("job") in jobs and person.get("name")
        )
    )


def _extract_director(crew_value: object) -> list[str]:
    """Return a one-element list containing the director's name, or []."""
    for person in parse_json_list(crew_value):
        if isinstance(person, dict) and person.get("job") == "Director":
            return [str(person.get("name", "")).replace(" ", "")]
    return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_feature_frame(
    data_dir: str | Path = "data",
    weights: dict[str, int] | None = None,
    cast_limit: int = 3,
) -> pd.DataFrame:
    """Load the TMDB CSV files from ``data_dir`` and preprocess them.

    See :func:`build_features` for the parameters and the returned columns.
    """
    movies, credits = load_base_datasets(data_dir)
    return build_features(movies, credits, weights=weights, cast_limit=cast_limit)


def build_features(
    movies: pd.DataFrame,
    credits: pd.DataFrame,
    weights: dict[str, int] | None = None,
    cast_limit: int = 3,
) -> pd.DataFrame:
    """Merge and preprocess already-loaded TMDB DataFrames.

    Returns a DataFrame with columns:
        id, title, genres (list[str]), tags (str) — the bag-of-words input;
        overview, keyword_words (str) and keywords, lead_cast, cast,
        directors, writers, companies (list[str]) — the per-field input;
        year, vote_average, vote_count — used to rank close matches.

    Parameters
    ----------
    movies, credits:
        The raw TMDB movie and credit tables.
    weights:
        Per-field repetition weights.  Keys: overview, genres, keywords,
        cast, director.  Missing keys fall back to DEFAULT_WEIGHTS.
    cast_limit:
        Maximum number of cast members to include.  Defaults to 3.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}

    # ---- validate required columns ----------------------------------------
    required_movies = {"id", "title", "overview", "genres", "keywords"}
    required_credits = {"title", "cast", "crew"}
    missing_m = required_movies - set(movies.columns)
    missing_c = required_credits - set(credits.columns)
    if missing_m or missing_c:
        raise ValueError(
            "Dataset columns are incomplete. "
            f"movies missing: {sorted(missing_m)}; "
            f"credits missing: {sorted(missing_c)}"
        )

    # ---- merge (inner join to keep only matched rows) ----------------------
    # Titles are not unique in TMDB ("Batman", "The Host", ...), so join on the
    # movie ID whenever the credits table provides one.
    if "movie_id" in credits.columns:
        merged = movies.merge(
            credits[["movie_id", "cast", "crew"]], left_on="id", right_on="movie_id"
        )
    else:
        merged = movies.merge(credits[["title", "cast", "crew"]], on="title")
    frame = merged[
        ["id", "title", "overview", "genres", "keywords", "cast", "crew"]
    ].copy()

    # ---- fill missing values -----------------------------------------------
    frame = frame.dropna(subset=["title"])
    frame["overview"] = frame["overview"].fillna("").astype(str)
    frame["genres"] = frame["genres"].fillna("[]")
    frame["keywords"] = frame["keywords"].fillna("[]")
    frame["cast"] = frame["cast"].fillna("[]")
    frame["crew"] = frame["crew"].fillna("[]")

    # ---- extract structured features ---------------------------------------
    frame["genres_tokens"] = frame["genres"].map(_extract_names)
    frame["keywords_tokens"] = frame["keywords"].map(_extract_names)
    frame["cast_tokens"] = frame["cast"].map(
        lambda v: _extract_names(v, limit=cast_limit)
    )
    frame["director_tokens"] = frame["crew"].map(_extract_director)
    frame["overview_tokens"] = frame["overview"].map(str.split)

    # ---- construct weighted tags string ------------------------------------
    def _make_tags(row: pd.Series) -> str:
        parts: list[str] = []
        parts += row["overview_tokens"] * w["overview"]
        parts += row["genres_tokens"] * w["genres"]
        parts += row["keywords_tokens"] * w["keywords"]
        parts += row["cast_tokens"] * w["cast"]
        parts += row["director_tokens"] * w["director"]
        return " ".join(parts).lower()

    frame["tags"] = frame.apply(_make_tags, axis=1)

    # ---- per-field inputs for the hybrid model ------------------------------
    frame["keywords_list"] = frame["keywords_tokens"]
    frame["keyword_words"] = frame["keywords"].map(
        lambda v: " ".join(item.get("name", "") for item in parse_json_list(v))
    )
    frame["lead_cast"] = frame["cast_tokens"]
    frame["cast_wide"] = frame["cast"].map(lambda v: _extract_names(v, limit=6))
    frame["directors"] = frame["crew"].map(lambda v: _extract_crew(v, {"Director"}))
    frame["writers"] = frame["crew"].map(lambda v: _extract_crew(v, _WRITER_JOBS))

    # Columns used by the hybrid model that are not needed to build the tags
    extra = movies.drop_duplicates(subset="id").set_index("id").reindex(frame["id"])
    nothing = pd.Series([None] * len(frame), index=extra.index)
    frame["companies"] = [
        _extract_names(v, limit=3) for v in extra.get("production_companies", nothing)
    ]
    frame["year"] = pd.to_datetime(
        extra.get("release_date", nothing), errors="coerce"
    ).dt.year.to_numpy()
    for column in ("vote_average", "vote_count"):
        frame[column] = pd.to_numeric(extra.get(column, nothing), errors="coerce").fillna(0).to_numpy()

    # ---- deduplicate and reset index --------------------------------------
    frame = frame.drop_duplicates(subset="id").reset_index(drop=True)

    return frame[
        [
            "id", "title", "genres_tokens", "tags", "overview", "keyword_words",
            "keywords_list", "lead_cast", "cast_wide", "directors", "writers",
            "companies", "year", "vote_average", "vote_count",
        ]
    ].rename(
        columns={"genres_tokens": "genres", "keywords_list": "keywords", "cast_wide": "cast"}
    )
