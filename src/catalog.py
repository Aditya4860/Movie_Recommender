"""Display metadata helpers for the CineMatch interface and model build."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import load_base_datasets, parse_json_list


def _genre_names(value: object) -> list[str]:
    return [item["name"] for item in parse_json_list(value) if item.get("name")]


def build_catalog(data_dir: str | Path = "data") -> pd.DataFrame:
    """Build display metadata from the TMDB movie CSV."""
    movies, _ = load_base_datasets(data_dir)
    catalog = movies[
        ["id", "title", "overview", "genres", "release_date", "vote_average", "vote_count", "popularity", "runtime"]
    ].copy()
    catalog["genres"] = catalog["genres"].map(_genre_names)
    catalog["release_year"] = pd.to_datetime(catalog.pop("release_date"), errors="coerce").dt.year.astype("Int64")
    catalog["overview"] = catalog["overview"].fillna("No overview available.")
    catalog["vote_average"] = catalog["vote_average"].fillna(0.0)
    catalog["vote_count"] = catalog["vote_count"].fillna(0).astype(int)
    catalog["popularity"] = catalog["popularity"].fillna(0.0)
    catalog["runtime"] = catalog["runtime"].fillna(0).astype(int)
    return catalog.drop_duplicates(subset="id").reset_index(drop=True)


def title_labels(catalog: pd.DataFrame) -> dict[int, str]:
    """Map movie ID to its title, adding the year where titles collide."""
    labels = dict(zip(catalog["id"], catalog["title"]))
    for row in catalog[catalog["title"].duplicated(keep=False)].itertuples():
        year = "unknown year" if pd.isna(row.release_year) else int(row.release_year)
        labels[row.id] = f"{row.title} ({year})"
    return labels


def with_weighted_rating(catalog: pd.DataFrame) -> pd.DataFrame:
    """Add a score that shrinks ratings backed by few votes toward the mean."""
    rated = catalog[catalog["vote_count"] >= 100]
    mean_rating = rated["vote_average"].mean()
    vote_threshold = rated["vote_count"].quantile(0.60)
    weight = catalog["vote_count"] / (catalog["vote_count"] + vote_threshold)
    return catalog.assign(
        weighted_rating=weight * catalog["vote_average"] + (1 - weight) * mean_rating
    )


def top_movies(catalog: pd.DataFrame, count: int = 10) -> pd.DataFrame:
    """Rank titles with enough votes by a weighted rating score."""
    scored = with_weighted_rating(catalog)
    return scored[scored["vote_count"] >= 100].nlargest(count, "weighted_rating")


def genre_counts(catalog: pd.DataFrame) -> pd.DataFrame:
    """Return a chart-ready genre frequency table."""
    return (
        catalog.explode("genres")
        .dropna(subset=["genres"])
        .groupby("genres")
        .size()
        .sort_values(ascending=False)
        .head(12)
        .rename_axis("genre")
        .reset_index(name="movies")
    )
