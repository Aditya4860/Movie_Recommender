# CineMatch 🎬

A content-based movie recommender built on the TMDB 5000 dataset. Pick a film you liked and CineMatch finds others with a similar story, genres, keywords, cast, and director.

**[▶ Try the live app](https://movie-recommender-4860.streamlit.app/)**

[![Tests](https://github.com/Aditya4860/Movie_Recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/Aditya4860/Movie_Recommender/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

![CineMatch dashboard](docs/screenshot.png)

## Features

- **Recommendations** from 4,803 films, with a match score for each result
- **Two models to compare:** TF-IDF (default) and a `CountVectorizer` baseline
- **Explore** by title, genre, release year, and rating, ranked by a weighted rating
- **My list** and star ratings, kept for the current browser session
- **Posters and trailers** from the TMDB API (optional)
- **REST API** built with FastAPI, plus a command-line interface

## How it works

1. Movie and credit records are merged by TMDB movie ID.
2. The overview, genres, keywords, top three cast members, and director are combined into one weighted text field per film.
3. TF-IDF or `CountVectorizer` turns that text into vectors.
4. Cosine similarity compares every pair of films, and the 50 closest to each are saved in `models/`.
5. The app and API look up those saved neighbours, so nothing is trained at run time and the raw dataset is not needed to run them.

| Field | Weight |
|---|---|
| Overview | 1× |
| Cast (top 3) | 2× |
| Genres, keywords, director | 3× |

## Evaluation

Measured on a hand-curated set of 25 seed films ([data/evaluation_set.json](data/evaluation_set.json)):

| Model | P@5 | P@10 | R@5 | R@10 |
|---|---|---|---|---|
| CountVectorizer (baseline) | 12.0% | 8.0% | 9.5% | 12.8% |
| **TF-IDF (production)** | 11.2% | 8.4% | 9.0% | 13.8% |
| TF-IDF, boosted keywords and director | 12.0% | 7.6% | 10.0% | 12.4% |

The three are close: on a set this small, gaps under one point amount to a single hit. The scores are useful for comparing models, not as a measure of how much people will like the results.

## Run it locally

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Aditya4860/Movie_Recommender.git
cd Movie_Recommender
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Posters and trailers (optional)

Get a free [TMDB API key](https://www.themoviedb.org/settings/api) and put it in a `.env` file in the project root:

```bash
TMDB_API_KEY=your_api_key_here
```

Use the **API Key**, not the API Read Access Token.

## API

```bash
uvicorn api.main:app --reload
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status and model information |
| `GET /movies?search=batman` | Browse titles, with pagination |
| `GET /recommend?movie=Inception&k=5` | Up to 20 recommendations for a title |

Interactive docs are at `http://localhost:8000/docs`.

## Rebuild the model

Only needed if you change the features or weights. Download the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata), place `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `data/`, then run:

```bash
python scripts/build_model.py       # rebuild models/
python scripts/evaluate_models.py   # re-run the benchmark
```

Commit the updated files in `models/` afterwards.

With the dataset in place, you can also query from the terminal (this uses the `CountVectorizer` baseline unless you add `--method tfidf`):

```bash
python run_recommender.py "The Dark Knight" --count 3
```

```text
                title  similarity
The Dark Knight Rises        57.6
        Batman Begins        53.4
       Batman Returns        39.0
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Deployment

**Streamlit Community Cloud** (hosts the live app): create an app from this repository with branch `main` and main file `app.py`, choose Python 3.12, and add the key under **Secrets**:

```toml
TMDB_API_KEY = "your_api_key_here"
```

**Docker:**

```bash
docker build -t cinematch .
docker run -p 8501:8501 -e TMDB_API_KEY=your_api_key_here cinematch
```

## Project structure

```text
Movie_Recommender/
├── app.py          # Streamlit entry point
├── app_pages/      # Dashboard, Recommend, Explore, My list, About
├── api/            # FastAPI service
├── src/            # Preprocessing, model, persistence, UI helpers
├── models/         # Prebuilt model (committed)
├── scripts/        # Model build and benchmark
├── data/           # Evaluation set; CSVs go here when rebuilding
└── tests/
```

## Limitations and future work

- Recommendations use metadata only, not viewing behaviour, and some are weak. Collaborative filtering and a hybrid model are the natural next step.
- The dataset is a fixed snapshot, so newer films are missing.
- My list and ratings are lost when the session ends.

## Acknowledgments

This product uses the TMDB API but is not endorsed or certified by TMDB.

Movie data comes from [TMDB](https://www.themoviedb.org/) via the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata).

---

Developed as part of a BTech learning journey in Data Science and Machine Learning.
