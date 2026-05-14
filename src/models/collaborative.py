"""
Collaborative Filtering using SVD from the surprise library.
Includes time-decay weighted ratings to prioritise recent user activity.
"""

import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import cross_validate, train_test_split, GridSearchCV


def prepare_surprise_data(
    ratings_df: pd.DataFrame,
    rating_col: str = "rating",
    rating_scale: Tuple[float, float] = (0.5, 5.0),
) -> Dataset:
    """Convert a pandas DataFrame to a surprise Dataset object."""
    reader = Reader(rating_scale=rating_scale)
    return Dataset.load_from_df(
        ratings_df[["userId", "movieId", rating_col]],
        reader,
    )


def train_svd(
    data: Dataset,
    test_size: float = 0.2,
    random_state: int = 42,
    svd_random_state: Optional[int] = None,
    verbose: bool = True,
    **svd_kwargs,
) -> Tuple[SVD, list]:
    """Train SVD on a train/test split and return the model + test predictions."""
    trainset, testset = train_test_split(
        data, test_size=test_size, random_state=random_state
    )
    if svd_random_state is not None and "random_state" not in svd_kwargs:
        svd_kwargs["random_state"] = svd_random_state
    algo = SVD(verbose=verbose, **svd_kwargs)
    algo.fit(trainset)
    predictions = algo.test(testset)
    return algo, predictions


def cross_validate_svd(
    algo: SVD,
    data: Dataset,
    cv: int = 5,
    measures: Optional[List[str]] = None,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """Run k-fold cross-validation and return RMSE, MAE, FCP scores."""
    if measures is None:
        measures = ["RMSE", "MAE", "FCP"]

    return cross_validate(algo, data, measures=measures, cv=cv, verbose=verbose)


def tune_svd(
    data: Dataset,
    param_grid: Optional[Dict] = None,
    measures: Optional[List[str]] = None,
    cv: int = 3,
) -> Tuple[SVD, Dict]:
    """Grid-search over SVD hyperparameters and return the best model."""
    if param_grid is None:
        param_grid = {
            "n_factors": [50, 100, 150],
            "n_epochs": [20, 30],
            "lr_all": [0.005, 0.01],
            "reg_all": [0.02, 0.1],
        }
    if measures is None:
        measures = ["rmse", "mae"]

    gs = GridSearchCV(SVD, param_grid, measures=measures, cv=cv, refit=True)
    gs.fit(data)

    best_params = gs.best_params["rmse"]
    best_model = gs.best_estimator["rmse"]

    return best_model, best_params


def temporal_train_test_split(
    ratings_df: pd.DataFrame,
    test_size: float = 0.2,
    timestamp_col: str = "timestamp",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings chronologically so train contains older ratings than test."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if timestamp_col not in ratings_df.columns:
        raise ValueError(f"Missing timestamp column: {timestamp_col}")

    ordered = ratings_df.sort_values(timestamp_col, kind="mergesort").reset_index(drop=True)
    split_idx = int(len(ordered) * (1 - test_size))
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError("Temporal split would create an empty train or test set.")

    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()
    return train_df, test_df


def temporal_train_test_split_warm_users(
    ratings_df: pd.DataFrame,
    test_size: float = 0.2,
    timestamp_col: str = "timestamp",
    require_warm_items: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split where the test set keeps only warm users/items.

    Warm users are users that have at least one interaction in the train window.
    Optionally, warm items can also be enforced.
    """
    train_df, test_df = temporal_train_test_split(
        ratings_df,
        test_size=test_size,
        timestamp_col=timestamp_col,
    )

    warm_users = set(train_df["userId"].unique())
    warm_test = test_df[test_df["userId"].isin(warm_users)].copy()

    if require_warm_items:
        warm_items = set(train_df["movieId"].unique())
        warm_test = warm_test[warm_test["movieId"].isin(warm_items)].copy()

    warm_test = warm_test.reset_index(drop=True)
    return train_df.reset_index(drop=True), warm_test


def _surprise_testset(test_df: pd.DataFrame, rating_col: str) -> list:
    """Convert a DataFrame to Surprise's raw testset tuple format."""
    return list(
        test_df[["userId", "movieId", rating_col]]
        .itertuples(index=False, name=None)
    )


def compute_prediction_metrics(predictions: list) -> Dict[str, float]:
    """Compute RMSE/MAE/FCP for a list of Surprise predictions."""
    if len(predictions) == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "fcp": float("nan"),
            "n_eval": 0.0,
        }

    return {
        "rmse": accuracy.rmse(predictions, verbose=False),
        "mae": accuracy.mae(predictions, verbose=False),
        "fcp": accuracy.fcp(predictions, verbose=False),
        "n_eval": float(len(predictions)),
    }


def ranking_metrics_at_k(
    predictions: list,
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> Dict[str, float]:
    """Compute ranking metrics (Precision@K, Recall@K, NDCG@K) from Surprise predictions."""
    if k < 1:
        raise ValueError("k must be >= 1.")

    by_user: Dict[str, List] = {}
    for pred in predictions:
        uid = str(pred.uid)
        by_user.setdefault(uid, []).append(pred)

    precision_scores: List[float] = []
    recall_scores: List[float] = []
    ndcg_scores: List[float] = []

    for user_preds in by_user.values():
        ranked = sorted(user_preds, key=lambda p: p.est, reverse=True)
        top_k = ranked[:k]

        relevant_total = sum(1 for p in user_preds if p.r_ui >= relevance_threshold)
        hits = sum(1 for p in top_k if p.r_ui >= relevance_threshold)

        precision_scores.append(hits / k)
        recall_scores.append(hits / relevant_total if relevant_total > 0 else 0.0)

        dcg = 0.0
        for idx, pred in enumerate(top_k, start=1):
            rel = 1.0 if pred.r_ui >= relevance_threshold else 0.0
            if rel > 0:
                dcg += rel / np.log2(idx + 1)

        ideal_hits = min(relevant_total, k)
        if ideal_hits > 0:
            idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
            ndcg_scores.append(dcg / idcg)
        else:
            ndcg_scores.append(0.0)

    n_users = len(by_user)
    if n_users == 0:
        return {
            f"precision@{k}": float("nan"),
            f"recall@{k}": float("nan"),
            f"ndcg@{k}": float("nan"),
            "n_users_ranked": 0.0,
        }

    return {
        f"precision@{k}": float(np.mean(precision_scores)),
        f"recall@{k}": float(np.mean(recall_scores)),
        f"ndcg@{k}": float(np.mean(ndcg_scores)),
        "n_users_ranked": float(n_users),
    }


def filter_warm_start_predictions(
    predictions: list,
    train_df: pd.DataFrame,
) -> list:
    """Keep only predictions where both user and item exist in train_df."""
    known_users = {str(u) for u in train_df["userId"].unique()}
    known_items = {str(i) for i in train_df["movieId"].unique()}

    return [
        pred for pred in predictions
        if str(pred.uid) in known_users and str(pred.iid) in known_items
    ]


def get_cold_start_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, float]:
    """Measure user/item cold-start share in a chronological test window."""
    train_users = set(train_df["userId"].unique())
    train_items = set(train_df["movieId"].unique())
    test_users = set(test_df["userId"].unique())
    test_items = set(test_df["movieId"].unique())

    return {
        "test_user_cold_start_rate": 1 - (len(test_users & train_users) / len(test_users)),
        "test_item_cold_start_rate": 1 - (len(test_items & train_items) / len(test_items)),
    }


def train_svd_temporal(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rating_col: str = "rating",
    rating_scale: Tuple[float, float] = (0.5, 5.0),
    verbose: bool = True,
    **svd_kwargs,
) -> Tuple[SVD, list, Dict[str, float]]:
    """Train SVD on a chronological train set and evaluate on future ratings."""
    data = prepare_surprise_data(
        train_df,
        rating_col=rating_col,
        rating_scale=rating_scale,
    )
    trainset = data.build_full_trainset()
    testset = _surprise_testset(test_df, rating_col)

    algo = SVD(verbose=verbose, **svd_kwargs)
    algo.fit(trainset)
    predictions = algo.test(testset)

    metrics = {
        "rmse": accuracy.rmse(predictions, verbose=False),
        "mae": accuracy.mae(predictions, verbose=False),
        "fcp": accuracy.fcp(predictions, verbose=False),
        "n_train": float(len(train_df)),
        "n_test": float(len(test_df)),
    }
    metrics.update(get_cold_start_report(train_df, test_df))
    return algo, predictions, metrics


def temporal_cross_validate_svd(
    ratings_df: pd.DataFrame,
    n_splits: int = 3,
    initial_train_fraction: float = 0.50,
    rating_col: str = "rating",
    rating_scale: Tuple[float, float] = (0.5, 5.0),
    timestamp_col: str = "timestamp",
    verbose: bool = False,
    **svd_kwargs,
) -> pd.DataFrame:
    """Run expanding-window temporal CV for SVD.

    Each fold trains on older ratings and tests on the next chronological block.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1.")
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction must be between 0 and 1.")
    if timestamp_col not in ratings_df.columns:
        raise ValueError(f"Missing timestamp column: {timestamp_col}")

    ordered = ratings_df.sort_values(timestamp_col, kind="mergesort").reset_index(drop=True)
    initial_end = int(len(ordered) * initial_train_fraction)
    remaining = len(ordered) - initial_end
    fold_size = remaining // n_splits
    if initial_end <= 0 or fold_size <= 0:
        raise ValueError("Temporal CV configuration creates empty folds.")

    rows = []
    for fold in range(n_splits):
        train_end = initial_end + fold * fold_size
        test_end = initial_end + (fold + 1) * fold_size
        if fold == n_splits - 1:
            test_end = len(ordered)

        train_df = ordered.iloc[:train_end].copy()
        test_df = ordered.iloc[train_end:test_end].copy()
        _, _, metrics = train_svd_temporal(
            train_df,
            test_df,
            rating_col=rating_col,
            rating_scale=rating_scale,
            verbose=verbose,
            **svd_kwargs,
        )
        metrics["fold"] = float(fold + 1)
        metrics["train_end"] = float(train_end)
        metrics["test_start"] = float(train_end)
        metrics["test_end"] = float(test_end)
        rows.append(metrics)

    return pd.DataFrame(rows)


def tune_svd_temporal(
    ratings_df: pd.DataFrame,
    param_grid: Dict[str, List],
    n_splits: int = 3,
    initial_train_fraction: float = 0.50,
    rating_col: str = "rating",
    rating_scale: Tuple[float, float] = (0.5, 5.0),
    timestamp_col: str = "timestamp",
) -> Tuple[Dict, pd.DataFrame]:
    """Grid-search SVD params using temporal cross-validation."""
    from itertools import product

    keys = list(param_grid.keys())
    rows = []
    for values in product(*(param_grid[key] for key in keys)):
        params = dict(zip(keys, values))
        cv = temporal_cross_validate_svd(
            ratings_df,
            n_splits=n_splits,
            initial_train_fraction=initial_train_fraction,
            rating_col=rating_col,
            rating_scale=rating_scale,
            timestamp_col=timestamp_col,
            verbose=False,
            **params,
        )
        row = {
            **params,
            "mean_rmse": cv["rmse"].mean(),
            "mean_mae": cv["mae"].mean(),
            "mean_fcp": cv["fcp"].mean(),
            "std_rmse": cv["rmse"].std(ddof=0),
        }
        rows.append(row)

    results = pd.DataFrame(rows).sort_values("mean_rmse", ascending=True)
    best_params = {}
    for key in keys:
        value = (
            results.iloc[0][key].item()
            if hasattr(results.iloc[0][key], "item")
            else results.iloc[0][key]
        )
        template = param_grid[key][0]
        if isinstance(template, bool):
            value = bool(value)
        elif isinstance(template, int) and not isinstance(template, bool):
            value = int(value)
        elif isinstance(template, float):
            value = float(value)
        best_params[key] = value
    return best_params, results.reset_index(drop=True)


def get_cf_recommendations(
    user_id: int,
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    algo: SVD,
    top_n: int = 10,
) -> pd.DataFrame:
    """Predict ratings for unseen movies and return the top-N highest."""
    user_movies = set(ratings_df.loc[ratings_df["userId"] == user_id, "movieId"])
    all_movies = set(movies_df["movieId"])
    unseen = list(all_movies - user_movies)

    predictions = [algo.predict(user_id, mid) for mid in unseen]
    predictions.sort(key=lambda p: p.est, reverse=True)

    top_scores = pd.DataFrame({
        "movieId": [p.iid for p in predictions[:top_n]],
        "predicted_rating": [p.est for p in predictions[:top_n]],
    })
    return top_scores.merge(movies_df, on="movieId", how="left")


def save_cf_model(
    algo: SVD,
    output_dir: str = "models",
    filename: str = "svd_model.joblib",
) -> None:
    """Save trained SVD model to disk."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    joblib.dump(algo, path, compress=0)
    print(f"✅ SVD model saved to '{filename}'")


def load_cf_model(
    model_dir: str = "models",
    filename: str = "svd_model.joblib",
) -> SVD:
    """Load a trained SVD model from disk."""
    return joblib.load(os.path.join(model_dir, filename))
