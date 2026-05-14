"""
5_AI_Insights.py
================
AI-powered NLP features:
1. Natural Language Movie Search (TF-IDF on 1.9M user tags)
2. Sentiment Analysis Dashboard
3. Movie Mood Explorer

All results show TMDB posters, trailers, cast, and IMDb links.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import load_movies
from components.movie_card import render_movie_cards, render_movie_detail
from tmdb_service import (
    get_poster_url, get_trailer_url, get_overview,
    has_api_key, PLACEHOLDER_POSTER,
)


def _deployment_dir() -> Path:
    """Return the local deployment artifact directory."""
    import os

    return Path(os.getenv(
        "MOVIE_APP_LOCAL_DATA_DIR",
        str(Path(__file__).resolve().parents[2] / "data" / "deployment"),
    ))


st.markdown("""
<style>
    .ai-header {
        background: linear-gradient(135deg, #00b09b 0%, #667eea 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .ai-header h1 { color: white; margin: 0; font-size: 2em; }
    .ai-header p { color: rgba(255,255,255,0.85); margin: 5px 0 0 0; }
    .rank-badge {
        background: linear-gradient(135deg, #00b09b 0%, #667eea 100%);
        color: white;
        font-weight: 700;
        font-size: 1.1em;
        width: 32px; height: 32px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-top: 10px;
    }
    .tag-chip {
        display: inline-block;
        background: #e8f7f4;
        border: 1px solid #8fd4c9;
        border-radius: 20px;
        padding: 2px 10px;
        margin: 2px 3px;
        font-size: 0.8em;
        color: #145a51;
        font-weight: 500;
    }
</style>
<div class="ai-header">
    <h1>🧠 AI-Powered Insights</h1>
    <p>Natural Language Processing on 1.9 million user tags — search by description, 
    explore sentiment, and discover movie moods</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading NLP models...")
def load_nlp_models():
    """Load pre-computed TF-IDF and sentiment data."""
    base = _deployment_dir()
    try:
        with open(base / "tfidf_vectorizer.pkl", "rb") as f:
            tfidf = pickle.load(f)
        tfidf_matrix = load_npz(base / "tfidf_matrix.npz")
        with open(base / "tfidf_movie_ids.pkl", "rb") as f:
            movie_ids = pickle.load(f)
        sentiments = pd.read_pickle(base / "movie_sentiments.pkl")
        return tfidf, tfidf_matrix, movie_ids, sentiments
    except FileNotFoundError as e:
        st.error(f"NLP models not found: {e}")
        return None, None, None, None


@st.cache_resource(show_spinner=False)
def load_tag_lookup():
    """Load tags for 'why this movie?' feature."""
    base = _deployment_dir()
    try:
        tags_path = base / "tags_processed.pkl"
        if not tags_path.exists():
            tags_path = base.parent / "processed" / "tags_processed.pkl"
        tags = pd.read_pickle(tags_path)
        top_tags = (tags.groupby("movieId")["tag"]
                    .apply(lambda x: x.value_counts().head(8).index.tolist())
                    .to_dict())
        return top_tags
    except Exception:
        return {}


movies = load_movies()
nlp_result = load_nlp_models()
top_tags_lookup = load_tag_lookup()

if movies is None:
    st.error("Movie metadata could not be loaded.")
    st.stop()

if nlp_result[0] is None:
    st.error("NLP models not found. Please run the NLP pre-computation script first.")
    st.stop()

tfidf, tfidf_matrix, movie_ids, sentiments = nlp_result
movies_with_sentiment = movies.merge(sentiments, on="movieId", how="left")
use_tmdb = has_api_key()


def render_rich_result(row, rank, relevance=None, show_sentiment=False, show_tags=False):
    """Render a single movie result with poster, details, trailer link."""
    tmdb_id = row.get("tmdbId", None)
    title = row.get("title", "Unknown")
    genres = row.get("genres", "")
    wva = row.get("weightedVoteAverage", 0)
    imdb_id = row.get("imdbId", None)
    movie_id = row.get("movieId", None)

    col_poster, col_info, col_actions = st.columns([1.2, 5, 2])

    with col_poster:
        if use_tmdb and tmdb_id and pd.notna(tmdb_id):
            poster_url = get_poster_url(int(tmdb_id), size="w154")
            st.image(poster_url, width=100, caption=f"#{rank}")
        else:
            st.image(PLACEHOLDER_POSTER, width=100, caption=f"#{rank}")

    with col_info:
        st.markdown(f"**{title}**")
        if genres and pd.notna(genres):
            genre_pills = " · ".join(str(genres).split("|"))
            st.caption(f"🎭 {genre_pills}")
        if wva and pd.notna(wva):
            stars = "⭐" * min(int(round(wva)), 5)
            st.markdown(f"{stars} **{wva:.2f}**")
        if show_sentiment:
            sent = row.get("sentiment_compound", 0)
            if pd.notna(sent):
                emoji = "😊" if sent > 0.3 else "😐" if sent > -0.3 else "😢"
                st.caption(f"{emoji} Sentiment: {sent:.3f}")
        if relevance is not None:
            st.progress(min(relevance, 1.0), text=f"Match: {relevance*100:.1f}%")
        if show_tags and movie_id and movie_id in top_tags_lookup:
            tags = top_tags_lookup[movie_id]
            tags_html = " ".join([f'<span class="tag-chip">{t}</span>' for t in tags[:6]])
            st.markdown(f"🏷️ {tags_html}", unsafe_allow_html=True)

    with col_actions:
        if imdb_id and pd.notna(imdb_id):
            imdb_url = f"https://www.imdb.com/title/tt{int(imdb_id):07d}/"
            st.markdown(f"[🔗 IMDb]({imdb_url})")
        if use_tmdb and tmdb_id and pd.notna(tmdb_id):
            trailer = get_trailer_url(int(tmdb_id))
            if trailer:
                st.markdown(f"[▶️ Trailer]({trailer})")
            overview = get_overview(int(tmdb_id))
            if overview:
                with st.expander("📖 Plot"):
                    st.write(overview)


tab1, tab3 = st.tabs([
    "🔍 Natural Language Search",
    "🎭 Movie Mood Explorer",
])


# ── Tab 1: Natural Language Search ──
with tab1:
    st.markdown("#### 🔍 Describe the Movie You Want")
    st.markdown("""
    Type anything in **natural language** — our AI searches through **1.9 million user-generated tags** 
    using TF-IDF to find the most relevant movies. Each result shows the **matching tags** so you can 
    see *why* it was recommended.
    """)

    query = st.text_input(
        "What kind of movie are you looking for?",
        placeholder="e.g., 'dark comedy with plot twist' or 'romantic time travel'",
        key="nlp_search",
    )

    st.markdown("**💡 Try these:**")
    ex_cols = st.columns(5)
    examples = [
        "dark comedy plot twist",
        "romantic time travel",
        "scary psychological horror",
        "inspiring true story",
        "mind bending sci-fi",
    ]
    for i, ex in enumerate(examples):
        with ex_cols[i]:
            if st.button(f"✨ {ex}", key=f"ex_{i}", width="stretch"):
                query = ex

    n_results = st.slider("Number of results", 5, 20, 10, key="nlp_n")

    if query:
        with st.spinner(f"🔍 Searching 1.9M tags for \"{query}\"..."):
            query_vec = tfidf.transform([query])
            similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

            top_indices = similarities.argsort()[::-1][:n_results * 3]
            top_movie_ids = movie_ids[top_indices]
            top_scores = similarities[top_indices]

            results = pd.DataFrame({"movieId": top_movie_ids, "relevance": top_scores})
            results = results[results["relevance"] > 0.01]
            results = results.merge(movies, on="movieId", how="left")
            results = results.sort_values(
                ["relevance", "weightedVoteAverage"], ascending=[False, False]
            ).head(n_results)

            if len(results) > 0:
                st.markdown(f"### 🎬 Results for *\"{query}\"*")
                st.caption(f"{len(results)} movies found · Searched {len(movie_ids):,} tag profiles")

                feature_names = tfidf.get_feature_names_out()
                query_dense = query_vec.toarray().flatten()
                top_term_indices = query_dense.argsort()[::-1][:10]
                top_terms = [feature_names[i] for i in top_term_indices if query_dense[i] > 0]
                if top_terms:
                    terms_html = " ".join([f'<span class="tag-chip">{t}</span>' for t in top_terms])
                    st.markdown(f"**Search terms matched:** {terms_html}", unsafe_allow_html=True)
                    st.markdown("")

                for rank, (_, row) in enumerate(results.iterrows(), 1):
                    render_rich_result(row, rank, relevance=row["relevance"], show_tags=True)
                    if rank < len(results):
                        st.markdown("---")

                top_row = results.iloc[0]
                tmdb_id = top_row.get("tmdbId", None)
                if use_tmdb and tmdb_id and pd.notna(tmdb_id):
                    st.markdown("---")
                    st.markdown("### 🏆 Top Match — Full Detail")
                    render_movie_detail(top_row)
            else:
                st.info("No movies matched your description. Try different keywords!")


# ── Tab 2: Movie Mood Explorer ──
with tab3:
    st.markdown("#### 🎭 What's Your Mood?")
    st.markdown("Select a mood and let AI find the perfect movies for your vibe using **NLP + Sentiment Analysis**.")

    moods = {
        "😊 Happy & Fun": {
            "keywords": "funny comedy laugh fun silly hilarious entertaining",
            "sentiment_range": (0.2, 1.0),
            "color": "#FFD700",
            "desc": "Light-hearted comedies and feel-good films",
        },
        "😢 Emotional": {
            "keywords": "emotional cry touching heartwarming beautiful sad moving",
            "sentiment_range": (-0.2, 0.5),
            "color": "#6495ED",
            "desc": "Moving stories that tug at your heartstrings",
        },
        "😱 Thrilling": {
            "keywords": "scary horror creepy suspense thriller tense intense",
            "sentiment_range": (-1.0, 0.1),
            "color": "#DC143C",
            "desc": "Edge-of-your-seat suspense and horror",
        },
        "🤔 Mind-Bending": {
            "keywords": "twist mind-bending complex confusing deep philosophical cerebral",
            "sentiment_range": (-0.5, 0.5),
            "color": "#9370DB",
            "desc": "Complex plots that make you think",
        },
        "❤️ Romantic": {
            "keywords": "romantic love sweet beautiful relationship wedding passion",
            "sentiment_range": (0.1, 1.0),
            "color": "#FF69B4",
            "desc": "Love stories and romantic adventures",
        },
        "💪 Epic Action": {
            "keywords": "action adventure epic battle hero exciting explosive war",
            "sentiment_range": (-0.3, 0.5),
            "color": "#FF4500",
            "desc": "Explosive action and grand adventures",
        },
        "🧘 Calm & Cozy": {
            "keywords": "calm peaceful cozy warm gentle slice of life relaxing comfort",
            "sentiment_range": (0.0, 0.8),
            "color": "#87CEEB",
            "desc": "Soft, relaxing stories with a comforting tone",
        },
        "🕵️ Mystery & Detective": {
            "keywords": "mystery detective investigation clue puzzle noir suspense",
            "sentiment_range": (-0.4, 0.3),
            "color": "#708090",
            "desc": "Investigations, clues, and smart plot twists",
        },
        "🌌 Sci-Fi Exploration": {
            "keywords": "space future technology alien cosmic exploration sci-fi",
            "sentiment_range": (-0.2, 0.6),
            "color": "#4169E1",
            "desc": "Futuristic ideas, worlds, and space journeys",
        },
        "🧙 Fantasy Escape": {
            "keywords": "fantasy magic kingdom dragon quest mythical adventure",
            "sentiment_range": (-0.1, 0.7),
            "color": "#8A2BE2",
            "desc": "Magical worlds and imaginative adventures",
        },
        "👨‍👩‍👧 Family Friendly": {
            "keywords": "family kids wholesome friendship heartwarming adventure",
            "sentiment_range": (0.1, 1.0),
            "color": "#32CD32",
            "desc": "Accessible movies suitable for family viewing",
        },
        "🎬 Classic Cinema": {
            "keywords": "classic masterpiece timeless iconic old hollywood cinema",
            "sentiment_range": (-0.2, 0.8),
            "color": "#CD853F",
            "desc": "Landmark films with enduring cinematic value",
        },
        "📚 Documentary & Learning": {
            "keywords": "documentary real story history nature science biography",
            "sentiment_range": (-0.2, 0.6),
            "color": "#20B2AA",
            "desc": "Informative films grounded in real topics and stories",
        },
    }

    mood_options = list(moods.keys())
    selected_mood = st.selectbox(
        "Mood selector",
        options=mood_options,
        index=0,
        key="mood_selector",
    )
    st.caption(moods[selected_mood]["desc"])

    n_mood = st.slider("Number of movies to show", 5, 30, 10, key="mood_n")

    if selected_mood:
        mood_data = moods[selected_mood]
        with st.spinner(f"Finding {selected_mood} movies..."):
            query_vec = tfidf.transform([mood_data["keywords"]])
            similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

            top_indices = similarities.argsort()[::-1][:500]
            top_movie_ids = movie_ids[top_indices]
            top_scores = similarities[top_indices]

            candidates = pd.DataFrame({"movieId": top_movie_ids, "relevance": top_scores})
            candidates = candidates[candidates["relevance"] > 0.01]
            candidates = candidates.merge(movies_with_sentiment, on="movieId", how="left")

            s_min, s_max = mood_data["sentiment_range"]
            candidates = candidates[
                (candidates["sentiment_compound"] >= s_min) &
                (candidates["sentiment_compound"] <= s_max)
            ]
            candidates = candidates.sort_values(
                ["weightedVoteAverage", "relevance"], ascending=[False, False]
            ).head(n_mood)

            if len(candidates) > 0:
                st.markdown(f"### {selected_mood} Movies")
                st.caption(f"Found {len(candidates)} movies · Filtered by sentiment range [{s_min:.1f}, {s_max:.1f}]")

                render_movie_cards(candidates, max_cards=n_mood)

                st.markdown("---")
                st.markdown("#### 📋 Detailed Results")
                for rank, (_, row) in enumerate(candidates.iterrows(), 1):
                    render_rich_result(row, rank, relevance=row.get("relevance"),
                                      show_sentiment=True, show_tags=True)
                    if rank < len(candidates):
                        st.markdown("---")
            else:
                st.info("No movies found for this mood. Try another one!")
