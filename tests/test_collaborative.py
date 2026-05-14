"""
Unit tests for collaborative filtering helpers.
"""

import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.collaborative import (
    get_cold_start_report,
    temporal_cross_validate_svd,
    temporal_train_test_split,
    tune_svd_temporal,
)


@pytest.fixture
def sample_temporal_ratings():
    """Create ratings deliberately out of timestamp order."""
    return pd.DataFrame({
        "userId": [1, 2, 1, 3, 2],
        "movieId": [10, 10, 20, 30, 40],
        "rating": [4.0, 3.5, 5.0, 2.0, 4.5],
        "timestamp": [300, 100, 200, 500, 400],
    })


def test_temporal_train_test_split_orders_by_time(sample_temporal_ratings):
    train, test = temporal_train_test_split(sample_temporal_ratings, test_size=0.4)

    assert len(train) == 3
    assert len(test) == 2
    assert train["timestamp"].max() <= test["timestamp"].min()
    assert train["timestamp"].tolist() == [100, 200, 300]
    assert test["timestamp"].tolist() == [400, 500]


def test_temporal_train_test_split_rejects_bad_test_size(sample_temporal_ratings):
    with pytest.raises(ValueError):
        temporal_train_test_split(sample_temporal_ratings, test_size=1.0)


def test_cold_start_report(sample_temporal_ratings):
    train, test = temporal_train_test_split(sample_temporal_ratings, test_size=0.4)
    report = get_cold_start_report(train, test)

    assert report["test_user_cold_start_rate"] == pytest.approx(0.5)
    assert report["test_item_cold_start_rate"] == pytest.approx(1.0)


def test_temporal_cross_validate_svd_returns_folds():
    ratings = pd.DataFrame({
        "userId": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        "movieId": [1, 2, 3, 1, 2, 4, 2, 3, 4, 1, 3, 4],
        "rating": [4, 5, 3, 4, 2, 5, 3, 4, 4, 5, 2, 3],
        "timestamp": list(range(12)),
    })

    result = temporal_cross_validate_svd(
        ratings,
        n_splits=2,
        initial_train_fraction=0.5,
        n_factors=2,
        n_epochs=2,
        random_state=42,
    )

    assert len(result) == 2
    assert {"rmse", "mae", "fcp", "fold"}.issubset(result.columns)


def test_tune_svd_temporal_returns_best_params():
    ratings = pd.DataFrame({
        "userId": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        "movieId": [1, 2, 3, 1, 2, 4, 2, 3, 4, 1, 3, 4],
        "rating": [4, 5, 3, 4, 2, 5, 3, 4, 4, 5, 2, 3],
        "timestamp": list(range(12)),
    })

    params, result = tune_svd_temporal(
        ratings,
        param_grid={"n_factors": [2], "n_epochs": [2], "random_state": [42]},
        n_splits=2,
        initial_train_fraction=0.5,
    )

    assert params["n_factors"] == 2
    assert params["n_epochs"] == 2
    assert len(result) == 1
