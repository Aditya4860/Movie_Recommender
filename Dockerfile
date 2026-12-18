# CineMatch — Dockerfile
#
#   docker build -t cinematch .
#
# Streamlit UI:
#   docker run -p 8501:8501 -e TMDB_API_KEY=your_key cinematch
#
# FastAPI:
#   docker run -p 8000:8000 cinematch uvicorn api.main:app --host 0.0.0.0 --port 8000
#
# TMDB_API_KEY is optional (posters and trailers only).  Pass secrets at run
# time with -e or --env-file; never bake them into the image.
#
# The model artifacts in models/ are committed to git, so no dataset download
# or build step is needed.
# ---------------------------------------------------------------------------

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# Dependencies first, for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit/config.toml ./.streamlit/config.toml
COPY src/       ./src/
COPY api/       ./api/
COPY app_pages/ ./app_pages/
COPY assets/    ./assets/
COPY models/    ./models/
COPY app.py     ./

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501 8000

# Hosts such as Render and Cloud Run supply the port in $PORT.
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
