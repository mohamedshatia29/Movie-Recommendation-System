"""
Reusable data preprocessing functions for the Movie Recommendation System.
"""

import re
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def extract_genres(movies_df: pd.DataFrame) -> List[str]:
    """Get sorted list of unique genres from the pipe-separated genres column."""
    all_genres: set = set()
    for genre_str in movies_df["genres"].dropna():
        for genre in genre_str.split("|"):
            stripped = genre.strip()
            if stripped:
                all_genres.add(stripped)
    return sorted(all_genres)


def one_hot_encode_genres(movies_df: pd.DataFrame) -> pd.DataFrame:
    """Add binary 0/1 columns for each genre (e.g. Action=1, Comedy=0)."""
    df = movies_df.copy()
    genres = extract_genres(df)
    for genre in genres:
        df[genre] = 0

    for idx, row in df.iterrows():
        if pd.notna(row["genres"]):
            for genre in row["genres"].split("|"):
                g = genre.strip()
                if g in df.columns:
                    df.at[idx, g] = 1
    return df


def genres_to_pipe_string(row: pd.Series, genre_columns: List[str]) -> str:
    """Convert binary genre columns back to pipe-separated string like 'Action|Drama'."""
    active = [col for col in genre_columns if row.get(col, 0) == 1]
    return "|".join(active)


def compute_weighted_vote_average(
    movies_df: pd.DataFrame,
    quantile: float = 0.50,
) -> pd.DataFrame:
    """Apply IMDB's Bayesian weighted rating formula: WR = (v/(v+m))*R + (m/(v+m))*C.

    This prevents movies with very few votes from having misleadingly high averages.
    """
    df = movies_df.copy()

    m = df["vote_count"].quantile(quantile)
    c = df["vote_average"].mean()

    df["weightedVoteAverage"] = (
        (df["vote_count"] / (df["vote_count"] + m)) * df["vote_average"]
        + (m / (df["vote_count"] + m)) * c
    )

    df.drop(["vote_average", "vote_count"], axis="columns", inplace=True, errors="ignore")
    return df


def compute_time_decay_ratings(
    ratings_df: pd.DataFrame,
    decay_strength: float = 1.0,
) -> pd.DataFrame:
    """Weight ratings by recency using exponential decay.

    Recent ratings get more weight, oldest ratings keep ~37% weight (with default strength=1.0).
    """
    df = ratings_df.copy()
    max_ts = df["timestamp"].max()
    min_ts = df["timestamp"].min()
    time_range = max_ts - min_ts

    if time_range == 0:
        df["weightedRating"] = df["rating"].copy()
        return df

    normalized_age = (max_ts - df["timestamp"]) / time_range
    df["weightedRating"] = df["rating"] * np.exp(-decay_strength * normalized_age)
    return df


def clean_tags(tags_df: pd.DataFrame) -> pd.DataFrame:
    """NLP pipeline: lowercase, remove special chars, remove stopwords, lemmatize, drop rare tags."""
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    df = tags_df.copy()

    df["tag"] = df["tag"].str.lower()
    df["tag"] = df["tag"].str.replace(r"[^\w\s]", "", regex=True)
    df["tag"] = df["tag"].str.replace("_", " ").str.strip()
    df = df[df["tag"].str.len() > 0]
    df = df[~df["tag"].str.isdigit()]

    stop_words = set(stopwords.words("english"))
    df["tag"] = df["tag"].apply(
        lambda x: " ".join(w for w in x.split() if w not in stop_words)
    )

    df = df[df["tag"].str.contains(r"[a-zA-Z]", regex=True, na=False)]

    lemmatizer = WordNetLemmatizer()
    df["tag"] = df["tag"].apply(
        lambda tag: " ".join(lemmatizer.lemmatize(word) for word in tag.split())
    )

    tag_counts = df["tag"].value_counts()
    rare_tags = tag_counts[tag_counts <= 2].index
    df = df[~df["tag"].isin(rare_tags)]

    return df.reset_index(drop=True)


def add_datetime_features(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Extract year, month, day, dayName from the Unix timestamp column."""
    df = ratings_df.copy()
    df["dateTime"] = pd.to_datetime(df["timestamp"], unit="s")
    df["year"] = df["dateTime"].dt.year
    df["month"] = df["dateTime"].dt.month
    df["day"] = df["dateTime"].dt.day
    df["dayName"] = df["dateTime"].dt.day_name()
    return df


def extract_year_from_title(movies_df: pd.DataFrame) -> pd.DataFrame:
    """Pull the release year from titles like 'Toy Story (1995)' into a new column."""
    df = movies_df.copy()
    df["release_year"] = df["title"].str.extract(r"\((\d{4})\)$")
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    return df


def filter_low_activity_users(
    ratings_df: pd.DataFrame,
    min_ratings: int = 5,
) -> pd.DataFrame:
    """Remove users with fewer than min_ratings to reduce noise in CF models."""
    user_counts = ratings_df["userId"].value_counts()
    active_users = user_counts[user_counts >= min_ratings].index
    filtered = ratings_df[ratings_df["userId"].isin(active_users)]
    removed = len(ratings_df) - len(filtered)
    print(f"Removed {removed:,} ratings from users with <{min_ratings} ratings")
    return filtered.reset_index(drop=True)


def get_data_quality_report(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    tags_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate a summary table of data quality metrics across all tables."""
    rated_movies = set(ratings_df["movieId"].unique())
    all_movies = set(movies_df["movieId"].unique())
    unrated = all_movies - rated_movies

    no_genre = movies_df[movies_df["genres"] == "(no genres listed)"]
    dup_titles = movies_df[movies_df["title"].duplicated(keep=False)]

    report = pd.DataFrame({
        "Metric": [
            "Total movies",
            "Total ratings",
            "Total tags",
            "Unique users",
            "Movies with zero ratings",
            "Movies with '(no genres listed)'",
            "Duplicate titles",
            "Missing tags (NaN)",
            "Avg ratings per user",
            "Avg ratings per movie",
        ],
        "Value": [
            f"{len(movies_df):,}",
            f"{len(ratings_df):,}",
            f"{len(tags_df):,}",
            f"{ratings_df['userId'].nunique():,}",
            f"{len(unrated):,}",
            f"{len(no_genre):,}",
            f"{len(dup_titles):,}",
            f"{tags_df['tag'].isna().sum():,}",
            f"{len(ratings_df) / ratings_df['userId'].nunique():.0f}",
            f"{len(ratings_df) / ratings_df['movieId'].nunique():.0f}",
        ],
    })
    return report
