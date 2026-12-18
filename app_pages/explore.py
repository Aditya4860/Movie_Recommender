"""Movie explorer with in-library filtering."""

import streamlit as st

from src.api import prefetch_media
from src.catalog import with_weighted_rating
from src.ui import get_catalog, movie_row

_PAGE_SIZE = 12


def _show_more() -> None:
    st.session_state.explore_limit += _PAGE_SIZE


st.title("Explore the library")

catalog = get_catalog()
st.caption(f"Filter {len(catalog):,} TMDB films by genre, era, rating, and title.")
all_genres = sorted(catalog.explode("genres")["genres"].dropna().unique())
years = catalog["release_year"].dropna().astype(int)
year_bounds = (int(years.min()), int(years.max()))

# Applied filters outlive the widgets, which reset when you leave the page.
applied = st.session_state.setdefault(
    "explore_filters",
    {"query": "", "genres": [], "years": year_bounds, "rating": 6.5},
)
st.session_state.setdefault("explore_limit", _PAGE_SIZE)

with st.form("explore_form", border=True):
    query = st.text_input("Search titles", value=applied["query"], placeholder="Try: Batman, Matrix, Avatar…")
    selected_genres = st.multiselect("Genres", all_genres, default=applied["genres"])
    year_range = st.slider("Release years", *year_bounds, applied["years"])
    minimum_rating = st.slider("Minimum TMDB rating", 0.0, 10.0, applied["rating"], 0.5)
    submitted = st.form_submit_button("Apply filters", type="primary", icon=":material/filter_alt:")

if submitted:
    applied = {"query": query.strip(), "genres": selected_genres, "years": year_range, "rating": minimum_rating}
    st.session_state.explore_filters = applied
    st.session_state.explore_limit = _PAGE_SIZE

results = catalog[
    catalog["release_year"].between(*applied["years"]) & (catalog["vote_average"] >= applied["rating"])
]
if applied["query"]:
    results = results[results["title"].str.contains(applied["query"], case=False, na=False, regex=False)]
if applied["genres"]:
    wanted = set(applied["genres"])
    results = results[results["genres"].map(lambda items: bool(wanted & set(items)))]

st.caption(f"{len(results):,} matching movies, best-rated first")
if results.empty:
    st.info("No films match these filters. Try broadening your search.", icon=":material/search_off:")
    st.stop()

# A weighted score keeps a 10/10 from a single vote off the top of the list.
scores = with_weighted_rating(catalog)["weighted_rating"]
ranked = results.loc[scores.loc[results.index].sort_values(ascending=False).index]
page = ranked.head(st.session_state.explore_limit)

prefetch_media(page["id"])
for _, movie in page.iterrows():
    movie_row(movie)

if len(ranked) > len(page):
    st.button("Show more", icon=":material/expand_more:", on_click=_show_more)
