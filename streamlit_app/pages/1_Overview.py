"""
1_Overview.py
=============
Premium landing page with animated stats, movie search, and project overview.
"""

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException

from data_loader import load_movies
from components.movie_card import render_movie_cards

try:
    from st_keyup import st_keyup
except Exception:
    st_keyup = None


if "df" not in st.session_state:
    st.session_state.df = load_movies()

movies = st.session_state.df


def _safe_switch_page(page_file: str) -> None:
    """Switch page with fallback path handling for different execution contexts."""
    try:
        st.switch_page(f"pages/{page_file}")
    except StreamlitAPIException:
        st.switch_page(page_file)

st.markdown("""
<style>
    .hero-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 40px 30px;
        border-radius: 16px;
        margin-bottom: 30px;
        text-align: center;
    }
    .hero-container h1 {
        color: white;
        font-size: 2.5em;
        margin-bottom: 10px;
    }
    .hero-container p {
        color: rgba(255,255,255,0.8);
        font-size: 1.1em;
        max-width: 600px;
        margin: 0 auto;
    }
    .stat-card {
        background: linear-gradient(135deg, #232526 0%, #414345 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        color: white;
    }
    .stat-card h2 {
        color: white;
        font-size: 2em;
        margin: 0;
    }
    .stat-card p {
        color: rgba(255,255,255,0.9);
        margin: 5px 0 0 0;
        font-size: 0.9em;
    }
    .feature-card {
        background: #F5F7FF;
        border: 1px solid #CAD4FF;
        padding: 20px;
        border-radius: 12px;
        height: 160px;
        color: #1F2937 !important;
    }
    .feature-card * {
        color: #1F2937 !important;
    }
    .feature-card h4 {
        color: #2B2F3A !important;
        margin: 0 0 8px 0;
    }
    .feature-card p {
        color: #4B5563 !important;
        font-size: 0.9em;
    }
</style>

<div class="hero-container">
    <h1>Movie Recommendation Platform</h1>
    <p>Data-driven recommendation system combining collaborative filtering, content-based retrieval,
    and hybrid ranking, trained on the MovieLens 32M dataset.</p>
</div>
""", unsafe_allow_html=True)

if movies is not None:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <h2>{len(movies):,}</h2>
            <p>🎬 Movies</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="stat-card">
            <h2>32M+</h2>
            <p>⭐ Ratings</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="stat-card">
            <h2>200K+</h2>
            <p>👥 Users</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="stat-card">
            <h2>3</h2>
            <p>🤖 AI Models</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("")

st.markdown("### 🚀 What Can You Do?")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h4>👤 User-Based</h4>
        <p>Get personalised recommendations based on viewing history using SVD collaborative filtering</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h4>✨ Genre Explorer</h4>
        <p>Select your favourite genres and discover the highest-rated movies matching your taste</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h4>🎬 Movie Similarity</h4>
        <p>Find movies similar to ones you love using KNN content-based filtering</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")

col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("💡 Recommendations", type="primary", width="stretch"):
        _safe_switch_page("2_Recommendations.py")
with col2:
    if st.button("📊 Analytics", width="stretch"):
        _safe_switch_page("3_Analytics.py")
with col3:
    if st.button("🔬 Models", width="stretch"):
        _safe_switch_page("4_Model_Comparison.py")
with col4:
    if st.button("🧠 AI Insights", width="stretch"):
        _safe_switch_page("5_AI_Insights.py")

st.markdown("---")
st.markdown("### 🔍 Quick Movie Search")
if st_keyup is not None:
    user_input = st_keyup(
        "Search for a movie to explore:",
        placeholder="Type a movie title... (e.g., Inception, Toy Story, Matrix)",
        label_visibility="collapsed",
        debounce=200,
        key="overview_live_search",
    )
else:
    user_input = st.text_input(
        "Search for a movie to explore:",
        placeholder="Type a movie title... (e.g., Inception, Toy Story, Matrix)",
        label_visibility="collapsed",
        key="overview_live_search",
    )

if user_input and movies is not None:
    prefix_matches = movies[movies["title"].str.casefold().str.startswith(user_input.casefold())]
    contains_matches = movies[
        movies["title"].str.contains(user_input, case=False, na=False, regex=False)
    ]

    output = (
        pd.concat([prefix_matches, contains_matches])
        .drop_duplicates(subset=["title"], keep="first")
        .head(20)
    )

    if len(output) > 0:
        render_movie_cards(output, header=f"Results for '{user_input}'")
    else:
        st.info(f"No movies found matching '{user_input}'.")

st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; color: #6B7280;">
    <p>Movie Recommendation Platform · Streamlit Application</p>
    <p style="font-size: 0.8em;">Dataset: MovieLens 32M · Methods: Collaborative, Content-Based, and Hybrid Recommendation</p>
</div>
""", unsafe_allow_html=True)
