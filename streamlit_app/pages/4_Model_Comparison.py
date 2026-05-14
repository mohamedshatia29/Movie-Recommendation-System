"""
4_Model_Comparison.py
=====================
Model comparison dashboard showing how different recommendation
approaches produce different results for the same user.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_content_bundle, load_cf_bundle
from components.mode_toggle import resolve_light_mode

st.markdown("""
<style>
    .compare-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .compare-header h1 { color: white; margin: 0; font-size: 2em; }
    .compare-header p { color: rgba(255,255,255,0.8); margin: 5px 0 0 0; }
    .model-box {
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 10px;
    }
</style>
<div class="compare-header">
    <h1>🔬 Model Comparison</h1>
    <p>See how different AI approaches recommend different movies</p>
</div>
""", unsafe_allow_html=True)

light_mode = resolve_light_mode(key_prefix="compare_")

content_bundle = load_content_bundle()
if content_bundle is None:
    st.error("Could not load content-based models.")
    st.stop()

movies, features, knn_pl, title_to_idx, idx_to_title = content_bundle

SORT_COLS = [col for col in ["weightedVoteAverage", "popularity"] if col in movies.columns]
if SORT_COLS:
    DEFAULT_CANDIDATE_IDS = movies.sort_values(SORT_COLS, ascending=False)["movieId"].tolist()
else:
    DEFAULT_CANDIDATE_IDS = movies["movieId"].tolist()


def _cf_top_n_for_user(
    user_id: int,
    ratings_df: pd.DataFrame,
    algo_model,
    top_n: int = 5,
    candidate_pool_size: int = 8000,
) -> pd.DataFrame:
    """Generate CF top-N recommendations for a specific user."""
    user_ratings = ratings_df[ratings_df["userId"] == user_id]
    watched = set(user_ratings["movieId"])
    candidate_ids = DEFAULT_CANDIDATE_IDS[:candidate_pool_size]
    unseen_ids = [mid for mid in candidate_ids if mid not in watched]
    if not unseen_ids:
        return pd.DataFrame()

    preds = [algo_model.predict(user_id, mid) for mid in unseen_ids]
    preds.sort(key=lambda x: x.est, reverse=True)
    top_scores = pd.DataFrame(
        {
            "movieId": [pred.iid for pred in preds[:top_n]],
            "predicted_rating": [pred.est for pred in preds[:top_n]],
        }
    )
    return top_scores.merge(movies, on="movieId", how="left").dropna(subset=["title"])

st.markdown("### 📚 How Each Model Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="model-box">
        <h4>📐 Content-Based (KNN)</h4>
        <p><strong>Idea:</strong> "If you like Action + Sci-Fi movies, you'll like other Action + Sci-Fi movies"</p>
        <p><strong>How:</strong> Uses genre features + K-Nearest Neighbors to find similar movies by content</p>
        <p><strong>Strength:</strong> No cold-start problem — works even for new users</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="model-box">
        <h4>🤝 Collaborative Filtering (SVD)</h4>
        <p><strong>Idea:</strong> "Users who liked the same movies as you also liked these other movies"</p>
        <p><strong>How:</strong> Matrix factorisation (SVD) decomposes the user-movie matrix into latent factors</p>
        <p><strong>Strength:</strong> Discovers hidden patterns — can recommend unexpected gems</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="model-box">
        <h4>🔀 Hybrid</h4>
        <p><strong>Idea:</strong> "Combine both approaches for the best of both worlds"</p>
        <p><strong>How:</strong> Weighted blend: α×CF + (1-α)×CB with tuneable alpha parameter</p>
        <p><strong>Strength:</strong> More diverse and robust recommendations</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 📊 Model Performance (from NB05 Experiments)")

perf_data = {
    "Model": ["Raw SVD", "Weighted SVD (Time-Decay)", "Tuned SVD (GridSearchCV)"],
    # Synced with latest Notebook 05 output (random holdout section).
    "RMSE ↓": [0.9275, 0.7476, 0.9176],
    "MAE ↓": [0.7132, 0.5737, 0.7047],
    "FCP ↑": [0.5562, 0.5410, 0.5620],
}
perf_df = pd.DataFrame(perf_data)

st.dataframe(
    perf_df.style.highlight_min(subset=["RMSE ↓", "MAE ↓"], color="#2d6a4f")
                 .highlight_max(subset=["FCP ↑"], color="#2d6a4f")
                 .format({"RMSE ↓": "{:.4f}", "MAE ↓": "{:.4f}", "FCP ↑": "{:.4f}"}),
    width="stretch",
    hide_index=True,
)

col_err, col_rank = st.columns(2)

with col_err:
    fig_err = go.Figure()
    fig_err.add_trace(
        go.Bar(name="RMSE", x=perf_data["Model"], y=perf_data["RMSE ↓"], marker_color="#667eea")
    )
    fig_err.add_trace(
        go.Bar(name="MAE", x=perf_data["Model"], y=perf_data["MAE ↓"], marker_color="#764ba2")
    )
    fig_err.update_layout(
        barmode="group",
        title="Prediction Error Metrics (Lower Is Better)",
        yaxis_title="Error",
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1f2937"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_err, width="stretch")

with col_rank:
    fig_rank = go.Figure()
    fig_rank.add_trace(
        go.Bar(name="FCP", x=perf_data["Model"], y=perf_data["FCP ↑"], marker_color="#f5576c")
    )
    fig_rank.update_layout(
        barmode="group",
        title="Ranking Quality Metric (Higher Is Better)",
        yaxis_title="FCP",
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1f2937"),
        showlegend=False,
    )
    st.plotly_chart(fig_rank, width="stretch")

st.caption("Metrics source: notebooks/05_Collaborative_Filtering.ipynb (latest executed run).")

st.markdown("---")
st.markdown("### 🆚 Side-by-Side: Same Movie, Different Methods")

selected_movie = st.selectbox(
    "Pick a movie to compare:",
    options=movies["title"],
    index=None,
    placeholder="Search a movie...",
    key="compare_movie",
)

if selected_movie:
    col_cb, col_random = st.columns(2)

    with col_cb:
        st.markdown("#### 📐 Content-Based Recommendations")
        st.caption("Based on genre similarity (KNN)")
        try:
            index = title_to_idx[selected_movie]
            if hasattr(index, 'iloc'):
                index = int(index.iloc[0])
            else:
                index = int(index)
            vector = features.iloc[[index]]
            vector = knn_pl.named_steps["L2 normalization"].transform(vector)
            _, indices = knn_pl.named_steps["KNN"].kneighbors(vector, 8)
            result_indices = [i for i in indices[0] if i != index]
            cb_recs = movies[movies["title"].isin(idx_to_title.iloc[result_indices].tolist())]
            cb_recs = cb_recs.sort_values("weightedVoteAverage", ascending=False).head(5)

            for _, row in cb_recs.iterrows():
                wva = row.get("weightedVoteAverage", 0)
                st.markdown(f"• **{row['title']}** — ⭐ {wva:.2f}")
                st.caption(f"  {row.get('genres', '')}")
        except (KeyError, IndexError):
            st.error("Movie not found in content model")

    with col_random:
        st.markdown("#### 🤝 Collaborative Filtering (SVD)")
        st.caption("Based on user patterns learned from ratings")
        if light_mode:
            st.info("Enable heavy mode to see CF recommendations")
        else:
            cf_bundle = load_cf_bundle()
            if cf_bundle:
                ratings, algo, _ = cf_bundle
                selected_row = movies[movies["title"] == selected_movie].iloc[0]
                selected_movie_id = int(selected_row["movieId"])

                # Choose a representative user who strongly liked the selected movie.
                liked_rows = ratings[
                    (ratings["movieId"] == selected_movie_id) & (ratings["rating"] >= 4.0)
                ]
                if liked_rows.empty:
                    liked_rows = ratings[ratings["movieId"] == selected_movie_id]

                if liked_rows.empty:
                    st.info("No user-rating history found for this movie in CF data.")
                else:
                    candidate_users = liked_rows["userId"].drop_duplicates()
                    user_activity = (
                        ratings[ratings["userId"].isin(candidate_users)]
                        .groupby("userId")
                        .size()
                        .sort_values(ascending=False)
                    )
                    rep_user_id = int(user_activity.index[0])
                    st.caption(f"Representative user for comparison: {rep_user_id}")

                    cf_recs = _cf_top_n_for_user(
                        rep_user_id,
                        ratings,
                        algo,
                        top_n=5,
                        candidate_pool_size=8000,
                    )

                    if cf_recs.empty:
                        st.info("CF produced no candidates for this user/movie combination.")
                    else:
                        for _, row in cf_recs.iterrows():
                            pred = row.get("predicted_rating", np.nan)
                            if pd.notna(pred):
                                st.markdown(f"• **{row['title']}** — Predicted ★ {pred:.2f}")
                            else:
                                st.markdown(f"• **{row['title']}**")
                            st.caption(f"  {row.get('genres', '')}")

st.markdown("---")
st.markdown("""
> 📝 **Key Insight**: Content-based filtering finds movies with similar *features* (genres), 
> while collaborative filtering finds movies liked by *similar users*. The hybrid approach 
> combines both for more diverse, serendipitous recommendations.
""")
