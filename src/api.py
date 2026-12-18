"""TMDB integration (posters and trailers) for the CineMatch interface."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

load_dotenv()

_NO_MEDIA: dict[str, str | None] = {"poster": None, "trailer": None}


def _get_api_key() -> str | None:
    """Read the key from Streamlit secrets, falling back to the environment."""
    try:
        key = st.secrets.get("TMDB_API_KEY")
    except FileNotFoundError:  # no secrets.toml at all (local runs, Docker)
        key = None
    return key or os.getenv("TMDB_API_KEY")


TMDB_API_KEY = _get_api_key()


@st.cache_data(show_spinner=False, ttl="24h", max_entries=5000)
def _request_media(movie_id: int) -> dict[str, str | None]:
    """Fetch poster and trailer in one request.  Errors raise, so are not cached."""
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{movie_id}",
        params={"api_key": TMDB_API_KEY, "append_to_response": "videos"},
        timeout=5,
    )
    if response.status_code == 404:  # removed from TMDB: a permanent answer
        return dict(_NO_MEDIA)
    response.raise_for_status()
    data = response.json()

    poster = data.get("poster_path")
    trailer = next(
        (
            video["key"]
            for video in data.get("videos", {}).get("results", [])
            if video.get("site") == "YouTube" and video.get("type") == "Trailer" and video.get("key")
        ),
        None,
    )
    return {
        "poster": f"https://image.tmdb.org/t/p/w500{poster}" if poster else None,
        "trailer": f"https://www.youtube.com/watch?v={trailer}" if trailer else None,
    }


def fetch_media(movie_id: int) -> dict[str, str | None]:
    """Return ``{"poster": url, "trailer": url}``; values are None if unavailable."""
    if not TMDB_API_KEY:
        return dict(_NO_MEDIA)
    try:
        return _request_media(int(movie_id))
    except (requests.RequestException, ValueError):
        return dict(_NO_MEDIA)


def prefetch_media(movie_ids: Iterable[int]) -> None:
    """Warm the cache for a list of cards in parallel instead of one by one."""
    if not TMDB_API_KEY:
        return
    ctx = get_script_run_ctx()
    with ThreadPoolExecutor(
        max_workers=8,
        initializer=lambda: add_script_run_ctx(threading.current_thread(), ctx),
    ) as pool:
        list(pool.map(fetch_media, movie_ids))
