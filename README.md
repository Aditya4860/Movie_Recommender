# Movie Recommendation System 🎬

A content-based movie recommendation system built with the TMDB 5000 Movie Dataset. It suggests films with similar genres, plot keywords, leading cast members, and directors.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

## About the project

This project was created as a BTech machine-learning learning project. It demonstrates a complete content-based recommendation workflow: turning raw movie metadata into features, comparing those features mathematically, and presenting useful recommendations in a simple web interface.

The primary goal of this system is to help users discover new movies based on their favorite titles. By analyzing the inherent attributes of a movie (like its genre, plot summary, director, and cast), the system identifies and suggests films that share a similar DNA, without relying on collaborative user ratings or historical watch data.

## Features

- **Content-based filtering** using genres, overview, keywords, cast, and director
- **Cosine similarity** to rank the closest movies
- **Interactive Streamlit app** with searchable movie selection
- **Premium UI** with custom CSS, modern typography (Outfit/Inter), and glassmorphism
- **TMDB API integration** for fetching official movie posters and YouTube trailers
- **Interactive star ratings** and a personal "My List" to save favorites
- **Command-line interface** for quick testing
- Accepts either standard Kaggle TMDB filenames or `movies.csv` / `credits.csv`

## Project structure

```text
movie-recommendation-system/
├── app.py                 # Streamlit entry point
├── app_pages/             # Dashboard, Recommend, Explore, My list, About
├── api/main.py            # FastAPI service
├── src/                   # Preprocessing, model, persistence, UI helpers
├── models/                # Prebuilt model artifacts (committed)
├── scripts/               # build_model.py, evaluate_models.py
├── data/                  # TMDB CSV files (only needed to rebuild)
├── tests/
└── requirements.txt       # requirements-dev.txt adds the test tools
```

## Dataset

You only need the raw dataset to rebuild the model; running the app does not require it. Download the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and place these two files in `data/`:

- `tmdb_5000_movies.csv` (or `movies.csv`)
- `tmdb_5000_credits.csv` (or `credits.csv`)

The dataset includes metadata such as genres, plot overview, keywords, budget, revenue, cast, and crew. Dataset files are intentionally excluded from Git because they are large and externally hosted.

## How it works

1. Movie and credit records are merged by TMDB movie ID.
2. The overview, genres, keywords, top three cast members, and director are cleaned and combined into one text field.
3. TF-IDF (production) or `CountVectorizer` (baseline) converts the text into vectors.
4. Cosine similarity scores every movie pair, and the 50 closest films per movie are saved to `models/`.
5. The app and API look up those precomputed neighbours, so no training happens at run time.

## Getting started

### 1. Clone and install

```bash
git clone <your-repository-url>
cd movie-recommendation-system
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

### 2. Rebuild the model (optional)

The prebuilt model in `models/` works out of the box. After changing the features or weights, place the CSV files in `data/`, then run:

```bash
python scripts/build_model.py
```

### 3. Add TMDB API Key (Optional)

To see movie posters and trailers, create a `.env` file in the root directory and add your TMDB API Key:

```bash
TMDB_API_KEY=your_api_key_here
```

### 4. Run the web app

```bash
streamlit run app.py
```

Streamlit will open the recommender in your browser. Select a title and choose how many recommendations to display.

### Optional: run in the terminal

```bash
python run_recommender.py "The Dark Knight" --count 5
```

Example output:

```text
                  title  similarity
          The Dark Knight Rises        57.1
                   Batman Begins        54.3
```

### Optional: run the API

```bash
uvicorn api.main:app --reload
```

Interactive docs are at `http://localhost:8000/docs`.

### Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Deployment

### Streamlit Community Cloud

1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app** and select the repository, the `main` branch, and `app.py`.
3. Under **Advanced settings**, select Python 3.12. For posters and trailers, add this secret:

   ```toml
   TMDB_API_KEY = "your_api_key_here"
   ```

### Docker

```bash
docker build -t cinematch .
docker run -p 8501:8501 -e TMDB_API_KEY=your_key cinematch
```

## Technologies used

- **Python**: Core programming language.
- **Pandas**: Used for data manipulation, cleaning, and preprocessing of the TMDB dataset (merging dataframes, handling missing values, applying transformations).
- **Scikit-learn**: Used for machine learning tasks, specifically `TfidfVectorizer`, `CountVectorizer` for text vectorization (creating the bag-of-words model) and `cosine_similarity` for calculating the mathematical similarity between movie vectors.
- **Streamlit**: Used to build and serve the interactive web frontend for the recommendation engine, allowing users to easily search for and visualize recommendations.
- **TMDB API**: Used to fetch dynamic multimedia content (movie posters and YouTube trailers) to enrich the user interface.

## Future improvements

- Add collaborative filtering and a hybrid model

## Acknowledgments

This product uses the TMDB API but is not endorsed or certified by TMDB.

- [TMDB](https://www.themoviedb.org/) for movie metadata
- The [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

---

Developed as part of a BTech learning journey in Data Science and Machine Learning.
