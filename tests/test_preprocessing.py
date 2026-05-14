"""
test_preprocessing.py
=====================
Unit tests for the data preprocessing module.
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import (
    extract_genres,
    one_hot_encode_genres,
    compute_weighted_vote_average,
    compute_time_decay_ratings,
    add_datetime_features,
    genres_to_pipe_string,
)



@pytest.fixture
def sample_movies():
    """Create a small sample movies DataFrame for testing."""
    return pd.DataFrame({
        "movieId": [1, 2, 3, 4],
        "title": ["Movie A", "Movie B", "Movie C", "Movie D"],
        "genres": ["Action|Comedy", "Drama", "Action|Sci-Fi|Drama", "Comedy"],
        "vote_average": [7.5, 8.0, 6.5, 9.0],
        "vote_count": [1000, 50, 500, 5],
    })


@pytest.fixture
def sample_ratings():
    """Create sample ratings DataFrame."""
    return pd.DataFrame({
        "userId": [1, 1, 2, 2, 3],
        "movieId": [1, 2, 1, 3, 2],
        "rating": [4.0, 5.0, 3.5, 4.5, 2.0],
        "timestamp": [1000000, 1100000, 1200000, 1300000, 1400000],
    })



class TestExtractGenres:
    def test_basic_extraction(self, sample_movies):
        genres = extract_genres(sample_movies)
        assert "Action" in genres
        assert "Comedy" in genres
        assert "Drama" in genres
        assert "Sci-Fi" in genres
        assert len(genres) == 4

    def test_sorted_output(self, sample_movies):
        genres = extract_genres(sample_movies)
        assert genres == sorted(genres)

    def test_no_duplicates(self, sample_movies):
        genres = extract_genres(sample_movies)
        assert len(genres) == len(set(genres))


class TestOneHotEncodeGenres:
    def test_columns_created(self, sample_movies):
        df = one_hot_encode_genres(sample_movies)
        assert "Action" in df.columns
        assert "Comedy" in df.columns
        assert "Drama" in df.columns
        assert "Sci-Fi" in df.columns

    def test_correct_encoding(self, sample_movies):
        df = one_hot_encode_genres(sample_movies)
        movie_a = df[df["title"] == "Movie A"].iloc[0]
        assert movie_a["Action"] == 1
        assert movie_a["Comedy"] == 1
        assert movie_a["Drama"] == 0

    def test_original_unchanged(self, sample_movies):
        original_cols = list(sample_movies.columns)
        one_hot_encode_genres(sample_movies)
        assert list(sample_movies.columns) == original_cols


class TestWeightedVoteAverage:
    def test_output_has_weighted_column(self, sample_movies):
        df = compute_weighted_vote_average(sample_movies)
        assert "weightedVoteAverage" in df.columns

    def test_original_columns_dropped(self, sample_movies):
        df = compute_weighted_vote_average(sample_movies)
        assert "vote_average" not in df.columns
        assert "vote_count" not in df.columns

    def test_high_votes_closer_to_raw(self, sample_movies):
        df = compute_weighted_vote_average(sample_movies)
        movie_a = df[df["title"] == "Movie A"]["weightedVoteAverage"].values[0]
        assert abs(movie_a - 7.5) < 0.5

    def test_low_votes_pulled_to_mean(self, sample_movies):
        df = compute_weighted_vote_average(sample_movies)
        movie_d = df[df["title"] == "Movie D"]["weightedVoteAverage"].values[0]
        global_mean = sample_movies["vote_average"].mean()
        assert movie_d < 9.0
        assert movie_d > global_mean


class TestTimDecayRatings:
    def test_output_has_weighted_rating(self, sample_ratings):
        df = compute_time_decay_ratings(sample_ratings)
        assert "weightedRating" in df.columns

    def test_most_recent_highest_weight(self, sample_ratings):
        df = compute_time_decay_ratings(sample_ratings)
        max_ts = df["timestamp"].max()
        most_recent = df[df["timestamp"] == max_ts].iloc[0]
        assert most_recent["weightedRating"] == pytest.approx(
            most_recent["rating"], rel=0.01
        )

    def test_older_ratings_decayed(self, sample_ratings):
        df = compute_time_decay_ratings(sample_ratings)
        assert (df["weightedRating"] <= df["rating"] + 0.001).all()


class TestDatetimeFeatures:
    def test_columns_added(self, sample_ratings):
        df = add_datetime_features(sample_ratings)
        assert "dateTime" in df.columns
        assert "year" in df.columns
        assert "month" in df.columns
        assert "day" in df.columns
        assert "dayName" in df.columns

    def test_valid_datetime(self, sample_ratings):
        df = add_datetime_features(sample_ratings)
        assert pd.api.types.is_datetime64_any_dtype(df["dateTime"])


class TestGenresToPipeString:
    def test_basic_conversion(self):
        row = pd.Series({"Action": 1, "Comedy": 1, "Drama": 0})
        result = genres_to_pipe_string(row, ["Action", "Comedy", "Drama"])
        assert result == "Action|Comedy"

    def test_empty_genres(self):
        row = pd.Series({"Action": 0, "Comedy": 0})
        result = genres_to_pipe_string(row, ["Action", "Comedy"])
        assert result == ""
