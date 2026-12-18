"""Shared Streamlit loaders and small rendering helpers."""

from __future__ import annotations

import textwrap

import pandas as pd
import streamlit as st

from src.api import fetch_media
from src.model_store import load_model, load_movies
from src.recommender import MovieRecommender, VectorizerMethod

_MISSING_MODEL = "Model files are missing. Run `python scripts/build_model.py` and restart the app."


@st.cache_resource(show_spinner="Loading recommendation engine…")
def get_recommender(method: VectorizerMethod = "hybrid") -> MovieRecommender:
    """Return the persisted recommender for ``method``."""
    try:
        return load_model(method=method)
    except FileNotFoundError:
        st.error(_MISSING_MODEL)
        st.stop()


@st.cache_data(show_spinner=False)
def get_catalog() -> pd.DataFrame:
    try:
        return load_movies()
    except FileNotFoundError:
        st.error(_MISSING_MODEL)
        st.stop()


def _save(movie_id: int, title: str) -> None:
    if movie_id not in st.session_state.favourites:
        st.session_state.favourites.append(movie_id)
        st.toast(f"Added {title} to My list", icon=":material/bookmark_added:")


def _store_rating(movie_id: int, key: str) -> None:
    if st.session_state[key] is None:
        st.session_state.ratings.pop(movie_id, None)
    else:
        st.session_state.ratings[movie_id] = st.session_state[key]


def movie_row(movie: pd.Series, show_add: bool = True, match: float | None = None) -> None:
    """Render a compact, data-rich movie card."""
    movie_id = int(movie["id"])
    media = fetch_media(movie_id)

    with st.container(border=True):
        if media["poster"]:
            poster_col, left, right = st.columns([1, 4, 1], vertical_alignment="center")
            with poster_col:
                st.image(media["poster"], width="stretch")
        else:
            left, right = st.columns([5, 1], vertical_alignment="center")

        with left:
            year = "—" if pd.isna(movie.get("release_year")) else str(int(movie["release_year"]))
            st.markdown(f"#### {movie['title']}")
            st.caption(f"{year}  ·  {movie.get('genre_label', 'Unclassified')}")
            if match is not None:
                st.badge(f"Match score {match:.0f}", icon=":material/target:", color="violet")
            st.write(textwrap.shorten(str(movie.get("overview", "")), width=260, placeholder="…"))
            st.caption(
                f":material/star: {float(movie.get('vote_average', 0)):.1f}/10 "
                f"from {int(movie.get('vote_count', 0)):,} votes"
            )

            rating_key = f"rating_{movie_id}"
            if rating_key not in st.session_state:
                st.session_state[rating_key] = st.session_state.ratings.get(movie_id)

            st.write("Your rating:")
            st.feedback("stars", key=rating_key, on_change=_store_rating, args=(movie_id, rating_key))

        with right:
            if show_add:
                saved = movie_id in st.session_state.favourites
                st.button(
                    "Saved" if saved else "Save",
                    icon=":material/bookmark_added:" if saved else ":material/bookmark_add:",
                    key=f"save_{movie_id}",
                    disabled=saved,
                    width="stretch",
                    on_click=_save,
                    args=(movie_id, movie["title"]),
                )
            if media["trailer"]:
                st.link_button(
                    "Trailer",
                    url=media["trailer"],
                    icon=":material/play_circle:",
                    width="stretch",
                )
