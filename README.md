# Movie Recommendation System

A production-style hybrid recommender system built on MovieLens 32M, combining:
- Content-based filtering (KNN + cosine similarity)
- Collaborative filtering (SVD via `surprise`)
- Hybrid ranking strategies
- Time-decay weighted ratings
- Interactive Streamlit application

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![Streamlit 1.57+](https://img.shields.io/badge/Streamlit-1.57+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: MovieLens 32M](https://img.shields.io/badge/Dataset-MovieLens%2032M-blue)](https://grouplens.org/datasets/movielens/32m/)

## Overview

This repository implements a full end-to-end recommendation pipeline:
1. Acquire and inspect raw MovieLens data
2. Clean and preprocess ratings/movies/tags
3. Train content-based and collaborative models
4. Evaluate model quality with error and ranking metrics
5. Export deployment artifacts
6. Serve recommendations in a multi-page Streamlit app

It is designed as both:
- a research workflow (notebooks + experiments), and
- an application workflow (artifact loading + user-facing recommendations).

## Core Features

- User-based recommendations (SVD)
- Time-decay weighted collaborative model
- Content-based movie similarity (KNN)
- Genre-driven recommendation mode
- Hybrid model comparison page
- Analytics and AI insights pages
- Cold-start fallback behavior for unknown users
- Lite/Full performance modes for lower-memory environments
- TMDB free API enrichment for posters, trailers, and cast metadata

## Architecture

```mermaid
graph LR
    A[MovieLens 32M] --> B[Preprocessing]
    B --> C[Content Features]
    B --> D[Ratings Features + Time Decay]
    C --> E[KNN Content Model]
    D --> F[SVD Collaborative Models]
    E --> G[Hybrid/Comparison Layer]
    F --> G
    G --> H[Streamlit App]
    I[TMDB Free API] --> H
```

## Project Structure

```text
Movie-Recommendation-System/
├── notebooks/
│   ├── 01_Data_Acquisition.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Data_Preprocessing.ipynb
│   ├── 04_Content_Based_Filtering.ipynb
│   ├── 05_Collaborative_Filtering.ipynb
│   ├── 06_Hybrid_Recommender.ipynb
│   └── 07_Model_Export.ipynb
├── src/
│   ├── data/preprocessing.py
│   ├── models/content_based.py
│   ├── models/collaborative.py
│   └── utils/
│       ├── api_client.py
│       └── visualization.py
├── streamlit_app/
│   ├── app.py
│   ├── data_loader.py
│   ├── tmdb_service.py
│   ├── components/
│   └── pages/
├── tests/
│   ├── test_preprocessing.py
│   └── test_collaborative.py
├── config/
│   ├── config.yaml
│   └── .env.example
├── requirements.txt
└── LICENSE
```

## Modeling Approach

### 1) Content-Based Filtering
- One-hot genre features + optional metadata features
- L2 normalization
- KNN retrieval with cosine distance
- Candidate ranking by similarity and quality signals

### 2) Collaborative Filtering
- Surprise SVD factorization on user-item ratings
- Raw-rating and time-decay weighted variants
- Random CV + temporal validation support
- Top-N recommendations by predicted unseen ratings

### 3) Temporal Weighting
- Exponential decay to emphasize recent user behavior:

\[
\text{weightedRating} = \text{rating} \cdot e^{-\lambda \cdot \text{normalizedAge}}
\]

- This helps the model reflect current preferences better than stale history.

## Evaluation Metrics

The project reports both prediction and ranking metrics:
- RMSE (lower is better)
- MAE (lower is better)
- FCP (higher is better)
- Precision@K / Recall@K / NDCG@K (higher is better, where reported)

Latest tracked SVD benchmark values:

| Model | RMSE | MAE | FCP |
|---|---:|---:|---:|
| Raw SVD | 0.9275 | 0.7132 | 0.5562 |
| Weighted SVD (Time-Decay) | 0.7476 | 0.5737 | 0.5410 |
| Tuned SVD (GridSearchCV) | 0.9176 | 0.7047 | 0.5620 |

Notes:
- Weighted SVD predicts a different target (`weightedRating`), so direct RMSE comparison with raw-rating models must be interpreted carefully.
- Notebook 05 includes temporal validation sections for leakage-aware discussion.

## Quick Start

### Requirements
- Python 3.10+
- Recommended RAM: 8 GB+ (16 GB preferred for full local workflow)
- Disk: enough space for MovieLens data + exported artifacts

### Installation

```bash
git clone https://github.com/mohamedshatia29/Movie-Recommendation-System.git
cd Movie-Recommendation-System
pip install -r requirements.txt
```

### Run Notebooks

Run notebooks in order:
`01` -> `02` -> `03` -> `04` -> `05` -> `06` -> `07`

```bash
jupyter notebook
```

### Run Streamlit App

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

## Environment Variables

Use [`config/.env.example`](config/.env.example) as template.

Important variables:
- `TMDB_API_TOKEN` (for notebook/src TMDB client)
- `TMDB_API_KEY` (for Streamlit TMDB enrichment)
- `MOVIE_APP_LIGHT_MODE` (`1` for lite mode, `0` for full)
- `MOVIE_APP_LOCAL_DATA_DIR` (optional local artifact directory)

TMDB is used through the free API tier. Missing poster/trailer metadata may occur for some titles; the app uses graceful fallbacks.

## Testing

```bash
pytest tests/ -v
```

## Reproducibility and Validation

To validate recommendation correctness:
1. Use known user IDs in full mode
2. Compare `Recently Watched` vs `Recommended For You`  
3. Verify recommended movies are unseen by that user
4. Compare app metrics with notebook-exported metrics
5. Check cold-start fallback behavior for unknown users

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Contact

- GitHub: [MohamedShatia](https://github.com/mohamedshatia29)
- Email: mohamedshatia359@gmail.com
