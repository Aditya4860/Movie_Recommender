"""About — technical documentation for the CineMatch recommendation model."""

import pandas as pd
import streamlit as st


st.title("About CineMatch")
st.caption("A transparent, content-based movie recommender built on the TMDB 5000 dataset.")

with st.container(border=True):
    st.subheader(":material/database: Data")
    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset", "TMDB 5000")
    col2.metric("Movies", "4,803")
    col3.metric("Source", "Kaggle / TMDB API")
    st.markdown(
        "Movie metadata and credits are **joined on TMDB movie ID**, because titles are not unique."
    )

with st.container(border=True):
    st.subheader(":material/psychology: How films are compared")
    st.markdown(
        """
Each field gets its **own TF-IDF vectors and cosine similarity**, so a long plot summary
cannot drown out a shared director or studio. The similarities are then averaged with weights:

| Field | Weight |
|---|---|
| Lead cast (top 3), wider cast (top 6), production studios | 1.5 each |
| Plot overview, genres, keywords, directors, writers | 1.0 each |
| Individual words inside keywords | 0.5 |

People, keywords and studios are matched as whole names, so `Christopher Nolan`
never matches another `Christopher`.
        """
    )

with st.container(border=True):
    st.subheader(":material/sort: How matches are ranked")
    st.markdown(
        """
```
match score = content similarity × quality factor × era factor
```

- **Quality factor:** rises with the TMDB rating, discounted when there are few votes.
  The best films get at most **3×** the boost of the worst.
- **Era factor:** fades gently as release years grow apart.

Both only *scale* the content similarity, so a film with nothing in common with your pick
stays at zero however acclaimed it is. A match score is useful for ordering results,
not as a percentage of how alike two films are.
        """
    )

with st.container(border=True):
    st.subheader(":material/analytics: Benchmark results")
    st.markdown(
        "**MovieLens co-likes.** For each seed film, the relevant films are the 20 most often "
        "liked by the same real users. Settings were chosen on half of the seeds; these numbers "
        "come from the **other 244 seeds**, which tuning never saw."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Model": ["Hybrid (production)", "CountVectorizer (baseline)", "Most liked films, no matching"],
                "P@10": ["18.0%", "5.7%", "11.2%"],
                "NDCG@10": ["21.6%", "7.7%", "10.5%"],
            }
        ),
        hide_index=True,
    )
    st.markdown("**Hand-curated set.** 25 seed films, never used for tuning.")
    st.dataframe(
        pd.DataFrame(
            {
                "Model": ["Hybrid (production)", "CountVectorizer (baseline)", "TF-IDF, one bag of words"],
                "P@5": ["21.6%", "12.0%", "11.2%"],
                "P@10": ["16.8%", "8.0%", "8.4%"],
                "R@10": ["27.7%", "12.8%", "13.8%"],
            }
        ),
        hide_index=True,
    )
    st.caption("Reproduce with `scripts/evaluate_movielens.py` and `scripts/evaluate_models.py`.")

with st.container(border=True):
    st.subheader(":material/account_tree: Pipeline")
    st.markdown(
        """
```
TMDB CSV files
    │  src/preprocessing.py   merge on movie ID, extract each field
    ▼
src/recommender.py            per-field TF-IDF → weighted similarity → ranking
    │                         keep the 50 best matches per movie
    ▼
models/                       neighbors.npz + movies.parquet, committed to git
    ▼
App and API                   look up matches; no training in production
```
        """
    )

with st.container(border=True):
    st.subheader(":material/warning: Limitations")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
**System**

- Sees metadata, not your viewing behaviour, so results are the same for everyone.
- Films with sparse metadata get weaker matches.
- The dataset is a snapshot; newer films are missing.
- The quality factor makes obscure films less likely to appear.
            """
        )
    with right:
        st.markdown(
            """
**Evaluation**

- MovieLens users skew towards well-known films, so part of the ranking
  gain reflects that taste rather than closer matching.
- Co-liking two films is not the same as finding them similar.
- No A/B test or live user feedback.
            """
        )

st.caption("CineMatch is an open-source learning project. Source code and evaluation scripts are in the repository.")
