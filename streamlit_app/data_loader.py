"""
data_loader.py
==============
Centralised data loading for the Streamlit application.

Handles both local file loading and remote downloading from Google Drive,
with Streamlit caching for performance and memory-pressure resilience.
"""

import io
import json
import os
import os.path
from typing import Optional, Tuple

import joblib
import pandas as pd
import requests
import streamlit as st

MOVIES_URL = "https://drive.usercontent.google.com/u/0/uc?id=1-SJ8oASjn4Ubbm5VlLGJXju_HfYe_HJp&export=download"
RATINGS_URL = "https://drive.usercontent.google.com/download?id=1I5OyLwZs26RZtbG0QUpi9H0ntZv9Ov7C&export=download&authuser=0&confirm=t&uuid=9da5ac1b-c3c3-410f-8d00-2f001585b64d&at=APvzH3ootqPTp4kiQ44Ew8EDit-R%3A1735991866003"
SVD_URL = "https://drive.usercontent.google.com/download?id=1-EZ3pUuoKn_C8RXuM-n8W8coo-20q4nB&export=download&authuser=0&confirm=t&uuid=f4f15388-b689-4fe7-aebe-b5ca56adda7f&at=APvzH3pCgFqBQ8ISNTL5zHrTIu5u%3A1735951544081"
WEIGHTED_SVD_URL = "https://drive.usercontent.google.com/download?id=1-9F142ZpJTyJCyP46NVwkButsVc7PfHC&export=download&authuser=0&confirm=t&uuid=7856b7f9-e65a-4c70-a719-8362fe70a431&at=APvzH3qxH32v9fKo2ASzcH4avHni%3A1735951432618"
KNN_URL = "https://drive.usercontent.google.com/u/0/uc?id=1-2j6yK1ajE37xifio-Eo1YLpbHsjLyLr&export=download"
TITLE_TO_IDX_URL = "https://drive.usercontent.google.com/u/0/uc?id=1-AoCFwt2MZ2ExVR1wt-LiT8IDehnvjUP&export=download"
IDX_TO_TITLE_URL = "https://drive.usercontent.google.com/u/0/uc?id=1-5kmSUkujuIKGAGHI76mRMZme6miXDCp&export=download"

LOCAL_DATA_DIR_ENV = "MOVIE_APP_LOCAL_DATA_DIR"
LOCAL_DATA_DIR_SECRET = "local_data_dir"
SOURCE_SESSION_KEY = "data_source_info"

MOVIES_FILE = "movies.pkl"
RATINGS_FILE = "ratings.pkl"
SVD_FILE = "svd.joblib"
WEIGHTED_SVD_FILE = "weighted_svd.joblib"
KNN_FILE = "knn.joblib"
TITLE_TO_IDX_FILE = "title_to_idx.pkl"
IDX_TO_TITLE_FILE = "idx_to_title.pkl"
RATINGS_SUMMARY_FILE = "ratings_summary.json"
GENRE_RATINGS_SUMMARY_FILE = "genre_ratings_summary.csv"

TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}

LOCAL_ALIASES = {
    MOVIES_FILE: ("movies_processed.pkl",),
    RATINGS_FILE: ("ratings_processed.pkl",),
    SVD_FILE: ("svd_production.joblib", "svd_raw.joblib"),
    WEIGHTED_SVD_FILE: ("svd_weighted.joblib",),
    KNN_FILE: ("knn_pipeline.joblib",),
}



def _flag_from(value: Optional[object]) -> Optional[bool]:
    """Parse a boolean-like value from config strings."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in TRUE_VALUES:
        return True
    if lowered in FALSE_VALUES:
        return False
    return None


def light_mode_enabled(default: bool = True) -> bool:
    """Return True when the app should avoid heavy data loads."""
    secret_value = None
    try:
        secret_value = st.secrets.get("light_mode", None)
    except Exception:
        secret_value = None

    env_value = os.getenv("MOVIE_APP_LIGHT_MODE")

    flag = _flag_from(secret_value)
    if flag is None:
        flag = _flag_from(env_value)
    if flag is None:
        return default
    return flag


def _download_bytes(url: str) -> io.BytesIO:
    """Download a file from URL and return as in-memory bytes."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return io.BytesIO(response.content)


def _local_dir() -> Optional[str]:
    """Get the local data directory from secrets or environment."""
    secret_value = None
    try:
        secret_value = st.secrets.get(LOCAL_DATA_DIR_SECRET, None)
    except Exception:
        secret_value = None
    env_value = os.getenv(LOCAL_DATA_DIR_ENV)
    configured = secret_value or env_value
    if configured:
        return configured

    repo_deployment = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "data", "deployment")
    )
    if os.path.exists(repo_deployment):
        return repo_deployment
    return None


def _maybe_local_bytes(filename: str) -> Optional[io.BytesIO]:
    """Try to load a file from the local data directory."""
    base = _local_dir()
    if not base:
        return None
    for candidate_name in (filename, *LOCAL_ALIASES.get(filename, ())):
        candidate = os.path.join(base, candidate_name)
        if os.path.exists(candidate):
            with open(candidate, "rb") as f:
                return io.BytesIO(f.read())
    return None


def _record_source(filename: str, source: str) -> None:
    """Track whether each file was loaded locally or remotely."""
    try:
        if SOURCE_SESSION_KEY not in st.session_state:
            st.session_state[SOURCE_SESSION_KEY] = {}
        st.session_state[SOURCE_SESSION_KEY][filename] = source
    except Exception:
        pass


def get_data_source_label() -> str:
    """Return 'local', 'remote', 'mixed', or 'unknown' based on session loads."""
    try:
        info = st.session_state.get(SOURCE_SESSION_KEY, {})
    except Exception:
        return "unknown"
    if not info:
        return "unknown"
    sources = set(info.values())
    if sources == {"local"}:
        return "local"
    if sources == {"remote"}:
        return "remote"
    if "local" in sources and "remote" in sources:
        return "mixed"
    return "unknown"


def _open_bytes(filename: str, url: str) -> io.BytesIO:
    """Load file from local dir if available, otherwise download."""
    local = _maybe_local_bytes(filename)
    if local is not None:
        _record_source(filename, "local")
        return local
    _record_source(filename, "remote")
    return _download_bytes(url)



@st.cache_data(show_spinner=False)
def load_movies() -> Optional[pd.DataFrame]:
    """Load and preprocess the movies DataFrame.

    The original row order is preserved because the KNN model and title index
    mappings are trained against this exact order.
    """
    try:
        movies = pd.read_pickle(_open_bytes(MOVIES_FILE, MOVIES_URL))
        dtype_map = {
            "movieId": "int32",
            "popularity": "float32",
            "runtime": "float32",
            "weightedVoteAverage": "float32",
        }
        for col, dtype in dtype_map.items():
            if col in movies:
                movies[col] = pd.to_numeric(movies[col], errors="coerce").astype(dtype)
        if "release_date" in movies:
            movies["release_date"] = pd.to_datetime(movies["release_date"], errors="coerce")
        return movies
    except MemoryError:
        st.error(
            "Not enough memory to load movie metadata. "
            "Staying in light mode — try running locally with more RAM."
        )
        return None


@st.cache_resource(show_spinner=False)
def load_content_bundle() -> Optional[Tuple[pd.DataFrame, pd.DataFrame, object, object, object]]:
    """Load all content-based filtering artifacts as a single bundle."""
    try:
        movies = load_movies()
        if movies is None:
            return None
        genre_columns = [
            "Action", "Adventure", "Animation",
            "Children", "Comedy", "Crime", "Documentary", "Drama",
            "Fantasy", "Film-Noir", "Horror", "IMAX", "Musical",
            "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
        ]
        features = movies[[c for c in genre_columns if c in movies.columns]]
        knn_pl = joblib.load(_open_bytes(KNN_FILE, KNN_URL))
        title_to_idx = pd.read_pickle(_open_bytes(TITLE_TO_IDX_FILE, TITLE_TO_IDX_URL))
        idx_to_title = pd.read_pickle(_open_bytes(IDX_TO_TITLE_FILE, IDX_TO_TITLE_URL))
        return movies, features, knn_pl, title_to_idx, idx_to_title
    except MemoryError:
        st.error(
            "Not enough memory to load content-based models. "
            "Staying in light mode — try running locally with more RAM."
        )
        return None


@st.cache_data(show_spinner=False)
def load_ratings() -> Optional[pd.DataFrame]:
    """Load the ratings DataFrame."""
    try:
        ratings = pd.read_pickle(_open_bytes(RATINGS_FILE, RATINGS_URL))
        dtype_map = {"userId": "int32", "movieId": "int32", "rating": "float32"}
        for col, dtype in dtype_map.items():
            if col in ratings:
                ratings[col] = pd.to_numeric(ratings[col], errors="coerce").astype(dtype)
        if "timestamp" in ratings:
            ratings["timestamp"] = pd.to_numeric(
                ratings["timestamp"], errors="coerce"
            ).astype("int32")
        return ratings
    except MemoryError:
        st.error(
            "Not enough memory to load ratings. "
            "Staying in light mode — try running locally with more RAM."
        )
        return None


@st.cache_data(show_spinner=False)
def load_ratings_summary() -> Optional[dict]:
    """Load lightweight ratings KPIs without loading the full ratings table when possible."""
    base = _local_dir()
    if base:
        summary_path = os.path.join(base, RATINGS_SUMMARY_FILE)
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                return json.load(f)

    try:
        ratings = load_ratings()
        if ratings is None:
            return None

        summary = {
            "total_ratings": int(len(ratings)),
            "unique_users": int(ratings["userId"].nunique()),
            "avg_rating": float(ratings["rating"].mean()),
        }

        if base:
            summary_path = os.path.join(base, RATINGS_SUMMARY_FILE)
            if not os.path.exists(summary_path):
                with open(summary_path, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
        return summary
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_genre_ratings_summary() -> Optional[pd.DataFrame]:
    """Load per-genre ratings summary without loading the full ratings table."""
    base = _local_dir()
    if not base:
        return None

    summary_path = os.path.join(base, GENRE_RATINGS_SUMMARY_FILE)
    if not os.path.exists(summary_path):
        return None

    try:
        df = pd.read_csv(summary_path)
        expected_cols = {"genre", "total_ratings", "unique_users", "avg_rating"}
        if not expected_cols.issubset(set(df.columns)):
            return None
        return df
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_cf_bundle() -> Optional[Tuple[pd.DataFrame, object, object]]:
    """Load all collaborative filtering artifacts as a single bundle."""
    try:
        ratings = load_ratings()
        if ratings is None:
            return None
        algo = joblib.load(_open_bytes(SVD_FILE, SVD_URL))
        weighted_algo = joblib.load(_open_bytes(WEIGHTED_SVD_FILE, WEIGHTED_SVD_URL))
        return ratings, algo, weighted_algo
    except MemoryError:
        st.error(
            "Not enough memory to load collaborative filtering models. "
            "Staying in light mode — try running locally with more RAM."
        )
        return None
