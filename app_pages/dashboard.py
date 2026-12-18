"""Home dashboard for CineMatch."""

import streamlit as st

from src.api import prefetch_media
from src.catalog import genre_counts, title_labels, top_movies
from src.ui import get_catalog, movie_row


st.title("Find your next great movie")

catalog = get_catalog()
st.caption(f"Explore a {len(catalog):,}-title TMDB library with a content-based similarity engine.")

with st.container(horizontal=True):
    st.metric("Movies in library", f"{len(catalog):,}", border=True)
    st.metric("Genres indexed", str(catalog.explode("genres")["genres"].nunique()), border=True)
    st.metric("Features compared", "7 signals", border=True, help="Plot, genres, keywords, cast, director, writers, and studio")
    st.metric("Saved to my list", str(len(st.session_state.favourites)), border=True)

left, right = st.columns([1.2, 1])
with left:
    with st.container(border=True):
        st.subheader("Library by genre")
        st.caption("The most represented genres in the current dataset")
        st.bar_chart(genre_counts(catalog), x="genre", y="movies", horizontal=True)

with right:
    with st.container(border=True):
        st.subheader("Start with a favourite")
        st.write("Pick one film and let the model find titles with a similar story, genre, cast, crew, and studio.")
        movie_options = title_labels(catalog)
        selected_id = st.selectbox(
            "Choose a title",
            options=list(movie_options),
            format_func=movie_options.get,
            index=None,
            placeholder="Search the movie library…",
            key="dashboard_movie_id",
        )
        if st.button("Open recommendations", type="primary", icon=":material/auto_awesome:"):
            if selected_id:
                st.session_state.recommendation_seed_id = selected_id
                st.switch_page("app_pages/recommend.py")
            else:
                st.toast("Choose a movie first", icon=":material/info:")

st.header("Critically loved picks")
st.caption("Weighted rating balances review score with the size of the audience.")
picks = top_movies(catalog, 5)
prefetch_media(picks["id"])
for _, movie in picks.iterrows():
    movie_row(movie)
