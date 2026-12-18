"""Smoke tests: every Streamlit page renders without a TMDB key or CSV files."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch):
    # No network calls: an empty variable also stops .env from filling it in.
    monkeypatch.setenv("TMDB_API_KEY", "")
    return AppTest.from_file(APP, default_timeout=60).run()


def _assert_ok(at: AppTest) -> None:
    # A script that fails to compile reports no exception; it just renders nothing.
    assert at.title, "page rendered nothing"
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page", ["dashboard", "recommend", "explore", "favourites", "about"])
def test_page_renders(app, page):
    app.switch_page(f"app_pages/{page}.py").run()
    _assert_ok(app)


@pytest.mark.parametrize("method", ["hybrid", "count"])
def test_recommendations_use_the_selected_vectorizer(app, method):
    app.session_state["recommendation_seed_id"] = 27205  # Inception
    app.session_state["recommendation_method"] = method
    app.switch_page("app_pages/recommend.py").run()
    _assert_ok(app)
    label = "Hybrid" if method == "hybrid" else "CountVectorizer"
    assert any(f"Model: **{label}**" in c.value for c in app.caption)
    assert any(c.value == "MATCH 5" for c in app.caption)


def test_title_shared_by_two_films_is_recommendable(app):
    app.session_state["recommendation_seed_id"] = 2661  # the 1966 "Batman"
    app.switch_page("app_pages/recommend.py").run()
    _assert_ok(app)


def test_explore_search_is_literal_and_shows_more(app):
    app.switch_page("app_pages/explore.py").run()
    app.text_input[0].input("(")
    app.button[0].click().run()
    _assert_ok(app)


def test_save_then_list(app):
    app.button(key=next(b.key for b in app.button if b.key and b.key.startswith("save_"))).click().run()
    _assert_ok(app)
    assert len(app.session_state["favourites"]) == 1
    app.switch_page("app_pages/favourites.py").run()
    _assert_ok(app)


def test_posters_and_trailers_with_a_key(app, monkeypatch):
    import requests
    import streamlit as st

    import src.api

    calls = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "poster_path": "/poster.jpg",
                "videos": {"results": [{"site": "YouTube", "type": "Trailer", "key": "abc"}]},
            }

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse()

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(src.api, "TMDB_API_KEY", "test-key")
    st.cache_data.clear()
    try:
        app.run()
        _assert_ok(app)
        assert len(calls) == 5  # one request per card on the dashboard
        assert len(app.get("link_button")) == 5
    finally:
        st.cache_data.clear()  # do not leave fake media behind
