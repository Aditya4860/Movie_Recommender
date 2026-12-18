"""Model artifact persistence for CineMatch.

Artifact layout (all committed to git, so a deploy needs no CSV files)
---------------------------------------------------------------------
models/
    neighbors.npz   — top neighbours and scores per movie, per vectorizer
    movies.parquet  — display metadata, in the same row order as neighbors.npz
    manifest.json   — build timestamp, default method, weights, corpus size

Plain NumPy arrays and Parquet are used instead of pickles, so the artifacts
load across Python and library versions and cannot execute code on load.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.recommender import MovieRecommender

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

_NEIGHBORS_FILE = "neighbors.npz"
_MOVIES_FILE = "movies.parquet"
_MANIFEST_FILE = "manifest.json"


def save_model(
    recommenders: Sequence[MovieRecommender],
    catalog: pd.DataFrame,
    models_dir: str | Path = MODELS_DIR,
    weights: dict[str, int] | None = None,
) -> Path:
    """Persist fitted recommenders and their display metadata.

    Parameters
    ----------
    recommenders:
        Recommenders fitted on the same movies with different vectorizers.
        The first one is the default (production) model.
    catalog:
        Display metadata from ``src.catalog.build_catalog``.
    models_dir:
        Directory to write artifacts into.  Created if absent.
    weights:
        The feature weights used during training (recorded in the manifest).

    Returns
    -------
    Path to the manifest JSON file.
    """
    out = Path(models_dir)
    out.mkdir(parents=True, exist_ok=True)

    ids = recommenders[0].movies["id"].to_numpy()
    arrays: dict[str, np.ndarray] = {}
    for rec in recommenders:
        if not np.array_equal(rec.movies["id"].to_numpy(), ids):
            raise ValueError("All recommenders must be fitted on the same movies.")
        arrays[f"{rec.method}_neighbors"] = rec.neighbors
        arrays[f"{rec.method}_scores"] = rec.scores

    np.savez_compressed(out / _NEIGHBORS_FILE, **arrays)
    catalog.set_index("id").loc[ids].reset_index().to_parquet(out / _MOVIES_FILE, index=False)

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "method": recommenders[0].method,
        "methods": [rec.method for rec in recommenders],
        "weights": weights or {},
        "corpus_size": int(len(ids)),
        "neighbors_per_movie": int(recommenders[0].neighbors.shape[1]),
        "artifacts": {"neighbors": _NEIGHBORS_FILE, "movies": _MOVIES_FILE},
    }
    manifest_path = out / _MANIFEST_FILE
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[model_store] Saved to {out.resolve()}")
    for name in (_NEIGHBORS_FILE, _MOVIES_FILE):
        print(f"  {name}  ({(out / name).stat().st_size / 1e6:.1f} MB)")

    return manifest_path


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. "
            "Run `python scripts/build_model.py` to generate it."
        )
    return path


def load_movies(models_dir: str | Path = MODELS_DIR) -> pd.DataFrame:
    """Load the movie metadata saved with the model."""
    movies = pd.read_parquet(_require(Path(models_dir) / _MOVIES_FILE))
    movies["genres"] = movies["genres"].map(list)
    movies["genre_label"] = movies["genres"].map(lambda g: " • ".join(g) if g else "Unclassified")
    return movies


def load_model(
    models_dir: str | Path = MODELS_DIR, method: str | None = None
) -> MovieRecommender:
    """Load a persisted recommender (the default method unless one is given).

    Raises
    ------
    FileNotFoundError
        If the expected artifact files are missing.
    """
    method = method or load_manifest(models_dir).get("method", "hybrid")
    with np.load(_require(Path(models_dir) / _NEIGHBORS_FILE)) as arrays:
        neighbors = arrays[f"{method}_neighbors"]
        scores = arrays[f"{method}_scores"]
    return MovieRecommender(
        movies=load_movies(models_dir), neighbors=neighbors, scores=scores, method=method
    )


def load_manifest(models_dir: str | Path = MODELS_DIR) -> dict:
    """Return the saved manifest dict, or an empty dict if not found."""
    path = Path(models_dir) / _MANIFEST_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
