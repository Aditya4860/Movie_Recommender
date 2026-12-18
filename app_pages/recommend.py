"""Recommendation studio page."""

import streamlit as st

from src.api import prefetch_media
from src.catalog import title_labels
from src.ui import get_catalog, get_recommender, movie_row

_METHOD_LABELS = {"hybrid": "Hybrid", "count": "CountVectorizer"}

st.title("Recommendation studio")
st.caption("Find films that share meaningful metadata—not just the same genre.")

catalog = get_catalog()
movie_options = title_labels(catalog)
options_list = list(movie_options)

default_id = st.session_state.get("recommendation_seed_id")
default_index = options_list.index(default_id) if default_id in options_list else None

with st.form("recommendation_form", border=True):
    selected_id = st.selectbox(
        "What did you enjoy?",
        options_list,
        format_func=movie_options.get,
        index=default_index,
        placeholder="Search by movie title…",
    )
    result_count = st.segmented_control(
        "Number of results", [5, 8, 10], default=st.session_state.get("recommendation_count", 5)
    )
    method = st.segmented_control(
        "Model",
        options=list(_METHOD_LABELS),
        format_func=_METHOD_LABELS.get,
        default=st.session_state.get("recommendation_method", "hybrid"),
        help=(
            "**Hybrid** compares plot, genres, keywords, cast, director, writers and studio "
            "separately, then favours well-rated films from a similar era. "
            "**CountVectorizer** is the baseline using raw word frequency (bag-of-words)."
        ),
    )
    submitted = st.form_submit_button(
        "Build recommendations", type="primary", icon=":material/auto_awesome:"
    )

if submitted and selected_id:
    st.session_state.recommendation_seed_id = selected_id
    st.session_state.recommendation_method = method or "hybrid"
    st.session_state.recommendation_count = result_count or 5

chosen_id = st.session_state.get("recommendation_seed_id")
if not chosen_id:
    st.info("Choose a title and build recommendations to begin.", icon=":material/lightbulb:")
    st.stop()

active_method = st.session_state.get("recommendation_method", "hybrid")
recommender = get_recommender(active_method)

source = catalog.loc[catalog["id"].eq(chosen_id)].iloc[0]
with st.container(border=True):
    st.markdown(f"### Starting from: {source['title']}")
    st.caption(
        f"{source['genre_label']}  ·  :material/star: {source['vote_average']:.1f}/10  ·  "
        f"Model: **{_METHOD_LABELS[active_method]}**"
    )
    st.write(source["overview"])

results = recommender.recommend(chosen_id, st.session_state.get("recommendation_count", 5))

st.header("Your matches")
prefetch_media(results["id"])
movies_by_id = catalog.set_index("id", drop=False)
for rank, result in enumerate(results.itertuples(), start=1):
    st.caption(f"MATCH {rank}")
    movie_row(movies_by_id.loc[result.id], match=result.similarity)
