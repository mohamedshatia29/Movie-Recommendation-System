"""
Content-Based Filtering using KNN with cosine similarity on genre features.
"""

import warnings
from typing import List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import Normalizer


def build_knn_pipeline(n_neighbors: int = 11) -> Pipeline:
    """Build a pipeline: L2 normalize features, then find nearest neighbours."""
    return Pipeline([
        ("L2 normalization", Normalizer(norm="l2")),
        ("KNN", NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_neighbors=n_neighbors,
        )),
    ])


def fit_content_model(
    features: pd.DataFrame,
    n_neighbors: int = 11,
) -> Pipeline:
    """Fit the KNN pipeline on the feature matrix and return it."""
    pipeline = build_knn_pipeline(n_neighbors)
    pipeline.fit(features)
    return pipeline


def get_content_recommendations(
    query: Union[str, np.ndarray],
    pipeline: Pipeline,
    features: pd.DataFrame,
    movies_df: pd.DataFrame,
    title_to_idx: pd.Series,
    idx_to_title: pd.Series,
    n_recommendations: int = 10,
    min_ratings: int = 50,
) -> pd.DataFrame:
    """Find similar movies by content. Query can be a movie title or a feature vector."""
    is_direct_vector = not isinstance(query, str)

    if is_direct_vector:
        vector = np.asarray(query, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)
        vector = pd.DataFrame(vector, columns=features.columns)
    else:
        idx_val = title_to_idx[query]
        index = int(idx_val.iloc[0]) if hasattr(idx_val, 'iloc') else int(idx_val)
        vector = features.iloc[[index]]

    if not isinstance(vector, pd.DataFrame) and vector.ndim == 1:
        vector = vector.reshape(1, -1)

    fetch_n = max(n_recommendations * 5, 50)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        vector = pipeline.named_steps["L2 normalization"].transform(vector)
        distances, indices = pipeline.named_steps["KNN"].kneighbors(
            vector, min(fetch_n, features.shape[0])
        )

    if is_direct_vector:
        result_indices = list(indices[0])
        result_distances = list(distances[0])
    else:
        mask = [i != index for i in indices[0]]
        result_indices = [int(i) for i, m in zip(indices[0], mask) if m]
        result_distances = [float(d) for d, m in zip(distances[0], mask) if m]

    candidates = movies_df.iloc[result_indices].copy()
    candidates["similarity"] = [1 - d for d in result_distances]

    if "rating_count" in candidates.columns and min_ratings > 0:
        candidates = candidates[candidates["rating_count"] >= min_ratings]

    if "weightedVoteAverage" in candidates.columns:
        candidates = candidates.sort_values(
            ["weightedVoteAverage", "similarity"],
            ascending=[False, False],
        )
    else:
        candidates = candidates.sort_values("similarity", ascending=False)

    return candidates.head(n_recommendations)


def save_content_model(
    pipeline: Pipeline,
    title_to_idx: pd.Series,
    idx_to_title: pd.Series,
    output_dir: str = "models",
) -> None:
    """Save the KNN pipeline and title mappings to disk."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    joblib.dump(pipeline, os.path.join(output_dir, "knn_pipeline.joblib"))
    title_to_idx.to_pickle(os.path.join(output_dir, "title_to_idx.pkl"))
    idx_to_title.to_pickle(os.path.join(output_dir, "idx_to_title.pkl"))
    print(f"✅ Content-based model saved ({3} artifacts)")


def load_content_model(
    model_dir: str = "models",
) -> Tuple[Pipeline, pd.Series, pd.Series]:
    """Load the KNN pipeline and title mappings from disk."""
    import os

    pipeline = joblib.load(os.path.join(model_dir, "knn_pipeline.joblib"))
    title_to_idx = pd.read_pickle(os.path.join(model_dir, "title_to_idx.pkl"))
    idx_to_title = pd.read_pickle(os.path.join(model_dir, "idx_to_title.pkl"))
    return pipeline, title_to_idx, idx_to_title
