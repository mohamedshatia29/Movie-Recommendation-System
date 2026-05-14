"""
2_Recommendations.py
====================
Professional recommendation page with three modes:
- User-Based (CF) with genre radar chart
- Custom Preferences with genre selection
- Movie Similarity (CB) with movie detail view
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import get_data_source_label, load_cf_bundle, load_content_bundle
from components.mode_toggle import resolve_light_mode
from components.movie_card import render_movie_cards, render_movie_detail

st.markdown("""
<style>
    .rec-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .rec-header h1 {
        color: white;
        margin: 0;
        font-size: 2em;
    }
    .rec-header p {
        color: rgba(255,255,255,0.8);
        margin: 5px 0 0 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px;
    }
</style>
<div class="rec-header">
    <h1>🎥 Movie Recommendation Engine</h1>
    <p>Discover your next favourite movie with AI-powered recommendations</p>
</div>
""", unsafe_allow_html=True)

light_mode = resolve_light_mode(key_prefix="model_")

content_bundle = load_content_bundle()
if content_bundle is None:
    st.session_state["model_heavy_mode_unlocked"] = False
    st.session_state["model_light_mode_override"] = True
    st.stop()

movies, features, knn_pl, title_to_idx, idx_to_title = content_bundle
st.caption(f"📡 Data source: {get_data_source_label()} · {len(movies):,} movies loaded")

SORT_COLS = [col for col in ["weightedVoteAverage", "popularity"] if col in movies.columns]
if SORT_COLS:
    DEFAULT_CANDIDATE_IDS = movies.sort_values(SORT_COLS, ascending=False)["movieId"].tolist()
else:
    DEFAULT_CANDIDATE_IDS = movies["movieId"].tolist()



def get_cf_recommendations(
    user_id,
    ratings,
    algo,
    weighted_algo,
    top_n=10,
    weighted=False,
    candidate_pool_size=8000,
):
    """Generate collaborative filtering recommendations for a user."""
    user_ratings = ratings[ratings["userId"] == user_id]
    user_movies = set(user_ratings["movieId"])
    if candidate_pool_size is not None and candidate_pool_size > 0:
        candidate_ids = DEFAULT_CANDIDATE_IDS[:candidate_pool_size]
        movies_to_predict = [mid for mid in candidate_ids if mid not in user_movies]
    else:
        all_movies = set(movies["movieId"])
        movies_to_predict = list(all_movies - user_movies)

    if len(movies_to_predict) == 0:
        return pd.DataFrame()

    selected_algo = weighted_algo if weighted else algo
    predictions = [selected_algo.predict(user_id, mid) for mid in movies_to_predict]
    if len(predictions) == 0:
        return pd.DataFrame()

    predictions.sort(key=lambda x: x.est, reverse=True)

    top_scores = pd.DataFrame({
        "movieId": [pred.iid for pred in predictions[:top_n]],
        "predicted_rating": [pred.est for pred in predictions[:top_n]],
    })
    recs = top_scores.merge(movies, on="movieId", how="left")
    return recs.dropna(subset=["title"]).reset_index(drop=True)


def get_popularity_fallback(top_n=10):
    """Fallback list for cold-start users."""
    if SORT_COLS:
        return movies.sort_values(SORT_COLS, ascending=False).head(top_n).copy()
    return movies.head(top_n).copy()


def get_content_recommendation(movie_name, n_movies=10, direct=False):
    """Get content-based recommendations using KNN."""
    if direct:
        vector = np.asarray(movie_name, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)
        vector = pd.DataFrame(vector, columns=features.columns)
    else:
        index = title_to_idx[movie_name]
        if hasattr(index, 'iloc'):
            index = int(index.iloc[0])
        else:
            index = int(index)
        vector = features.iloc[[index]]

    vector = knn_pl.named_steps["L2 normalization"].transform(vector)
    _, indices = knn_pl.named_steps["KNN"].kneighbors(
        vector,
        n_movies + 1,
    )

    if direct:
        result_indices = indices[0]
    else:
        result_indices = [i for i in indices[0] if i != index]

    return movies.iloc[result_indices].copy()


def build_genre_radar(user_ratings_df, title="Genre Profile"):
    """Build a radar/spider chart of user's genre preferences."""
    genre_cols = [
        "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
        "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
        "Thriller", "War", "Western",
    ]

    merged = user_ratings_df.merge(movies[["movieId"] + [g for g in genre_cols if g in movies.columns]],
                                    on="movieId", how="left")

    scores = {}
    for g in genre_cols:
        if g in merged.columns:
            scores[g] = (merged[g] * merged["rating"]).sum()

    if not scores or max(scores.values()) == 0:
        return None

    max_score = max(scores.values())
    labels = list(scores.keys())
    values = [scores[g] / max_score for g in labels]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=labels + [labels[0]],
        fill='toself',
        fillcolor='rgba(102, 126, 234, 0.3)',
        line=dict(color='#667eea', width=2),
        name=title,
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False),
            bgcolor='rgba(0,0,0,0)',
        ),
        showlegend=False,
        height=350,
        margin=dict(l=60, r=60, t=30, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(size=11),
    )
    return fig


tab1, tab2, tab3, tab4 = st.tabs([
    "👤 User-Based Recommendations",
    "✨ Custom Genre Preferences",
    "🎬 Movie Similarity",
    "🎯 Try It Yourself",
])


# ── Tab 1: User-Based (Collaborative Filtering) ──
with tab1:
    st.markdown("#### 👤 Personalised Recommendations Based on User History")
    st.markdown("Select a user to see what movies they've watched and what we recommend next.")

    if light_mode:
        st.info(
            "🔒 User-based recommendations require Full mode. "
            "Turn OFF the 'Lite performance mode' toggle in the sidebar to load the SVD models."
        )
        st.caption("You can still use a lightweight fallback list below.")
        light_recs = get_popularity_fallback(top_n=10)
        render_movie_cards(light_recs, "🔥 Popular Picks (Lite Mode)")
    else:
        default_uid = int(st.session_state.get("cf_last_user_id", 1))
        st.caption("Full collaborative models load only when you request recommendations.")

        col_input, col_toggle = st.columns([3, 1])
        with col_input:
            uid = int(
                st.number_input(
                    "🔍 Enter User ID",
                    min_value=1,
                    value=default_uid,
                    step=1,
                    help=(
                        "Known users return collaborative recommendations. "
                        "Unknown users trigger fallback recommendations."
                    ),
                )
            )
        with col_toggle:
            use_weighted = st.toggle("⏱️ Time-Decay Weights", False,
                                      help="Use time-decay weighted ratings (prioritises recent preferences)")

        if st.button("🚀 Get Recommendations", key="cf_recommend", type="primary"):
            st.session_state["cf_last_user_id"] = uid
            with st.spinner("Computing recommendations..."):
                cf_bundle = load_cf_bundle()
                if cf_bundle is None:
                    st.session_state["model_heavy_mode_unlocked"] = False
                    st.session_state["model_light_mode_override"] = True
                    st.stop()

                ratings, algo, weighted_algo = cf_bundle
                user_rated = ratings[ratings["userId"] == uid]

                if user_rated.empty:
                    st.warning(
                        "This user has no history in the collaborative model. "
                        "Showing popularity fallback recommendations."
                    )
                    fallback_recs = get_popularity_fallback(top_n=10)
                    render_movie_cards(fallback_recs, "🔥 Popular Picks (Cold-Start Fallback)")
                else:
                    st.caption(f"Using user ID {uid} with {len(user_rated):,} historical ratings.")
                    col_radar, col_stats = st.columns([1, 1])
                    with col_radar:
                        radar_fig = build_genre_radar(user_rated, f"User {uid}")
                        if radar_fig:
                            st.markdown("##### 📊 Genre Profile")
                            st.plotly_chart(radar_fig, width="stretch")

                    with col_stats:
                        st.markdown("##### 📈 User Statistics")
                        st.metric("Movies Rated", f"{len(user_rated):,}")
                        st.metric("Average Rating", f"{user_rated['rating'].mean():.2f} ⭐")
                        st.metric("Favourite Genre",
                                  movies[movies["movieId"].isin(user_rated["movieId"])]["genres"]
                                  .str.split("|").explode().value_counts().index[0])

                    st.markdown("---")

                    watched = movies[movies["movieId"].isin(user_rated["movieId"])]
                    watched = user_rated.merge(watched, on="movieId").sort_values(
                        ["rating", "popularity", "timestamp"], ascending=False
                    )
                    render_movie_cards(watched.head(10), "🎬 Recently Watched", show_rating=True)

                    st.markdown("---")

                    cf_recs = get_cf_recommendations(
                        uid,
                        ratings,
                        algo,
                        weighted_algo,
                        top_n=10,
                        weighted=use_weighted,
                        candidate_pool_size=8000,
                    )
                    if cf_recs.empty:
                        st.warning(
                            "Collaborative scoring returned no rows for this user. "
                            "Showing popularity fallback recommendations."
                        )
                        fallback_recs = get_popularity_fallback(top_n=10)
                        render_movie_cards(fallback_recs, "🔥 Popular Picks (Fallback)")
                    else:
                        st.caption(f"Generated {len(cf_recs):,} recommendations.")
                        render_movie_cards(cf_recs, "💡 Recommended For You")


# ── Tab 2: Custom Preferences ──
with tab2:
    st.markdown("#### ✨ Tell Us What You Like")
    st.markdown("Select your favourite genres and we'll find the perfect movies for you.")

    genre_columns = list(features.columns)
    selected_genres = st.multiselect(
        "🎭 Choose your favourite genres:",
        genre_columns,
        default=["Action", "Sci-Fi"],
        help="Select one or more genres to get personalised recommendations",
    )

    n_recs = st.slider("Number of recommendations", 5, 30, 10)

    if st.button("🎯 Find Movies For Me", key="custom_recommend", type="primary"):
        if selected_genres:
            with st.spinner("Finding the perfect movies for you..."):
                profile = np.array(
                    [1 if g in selected_genres else 0 for g in genre_columns],
                    dtype=np.float32,
                ).reshape(1, -1)

                recs = get_content_recommendation(profile, n_movies=n_recs * 3, direct=True)
                recs = recs.sort_values(
                    ["weightedVoteAverage", "popularity"], ascending=False
                ).head(n_recs)
                render_movie_cards(recs, f"🎬 Top Picks for {' + '.join(selected_genres)}")
        else:
            st.warning("⚠️ Please select at least one genre to get recommendations.")


# ── Tab 3: Movie Similarity ──
with tab3:
    st.markdown("#### 🎬 Find Similar Movies")
    st.markdown("Pick a movie and discover similar titles based on content analysis.")

    selected_movie = st.selectbox(
        "🔍 Search for a movie",
        options=movies["title"],
        index=None,
        placeholder="Type to search... (e.g., Inception, Toy Story)",
    )

    if selected_movie:
        movie_info = movies[movies["title"] == selected_movie].iloc[0]

        render_movie_detail(movie_info)

        st.markdown("---")

        if st.button("🔮 Find Similar Movies", key="similarity_recommend", type="primary"):
            with st.spinner("Finding similar movies..."):
                try:
                    recs = get_content_recommendation(selected_movie, n_movies=12)
                    recs = recs.sort_values("weightedVoteAverage", ascending=False)
                    render_movie_cards(recs, f"Movies Similar to {selected_movie}")
                except (KeyError, IndexError):
                    st.error(f"Could not find recommendations for '{selected_movie}'")


# ── Tab 4: Try It Yourself ──
with tab4:
    st.markdown("#### 🎯 Rate Movies & Get Personalised Recommendations")
    st.markdown("""
    **Search and rate movies you know** — our AI builds your taste profile 
    and recommends movies **just for you** from our database of **{:,} movies**.
    """.format(len(movies)))

    if "try_movies" not in st.session_state:
        st.session_state.try_movies = []

    st.markdown("##### 🔍 Search & Add Movies to Rate")
    search_movie = st.selectbox(
        "Search any movie from our database:",
        options=movies["title"],
        index=None,
        placeholder="Type to search... (e.g., Inception, Avatar, Parasite)",
        key="try_search",
    )
    if search_movie and search_movie not in st.session_state.try_movies:
        st.session_state.try_movies.append(search_movie)

    st.markdown("**💡 Quick add popular movies:**")
    quick_movies = [
        "Inception (2010)", "Matrix, The (1999)", "Titanic (1997)",
        "Dark Knight, The (2008)", "Forrest Gump (1994)", "Pulp Fiction (1994)",
        "Toy Story (1995)", "Interstellar (2014)", "Fight Club (1999)",
        "Avengers, The (2012)", "Jurassic Park (1993)", "Lion King, The (1994)",
    ]
    quick_cols = st.columns(6)
    for i, qm in enumerate(quick_movies):
        with quick_cols[i % 6]:
            if st.button(qm.split(" (")[0], key=f"quick_{i}", width="stretch"):
                if qm not in st.session_state.try_movies:
                    st.session_state.try_movies.append(qm)

    st.markdown("---")

    selected_titles = st.session_state.try_movies
    selected_movies_df = movies[movies["title"].isin(selected_titles)].drop_duplicates(subset="title")

    if len(selected_movies_df) == 0:
        st.info("👆 Search or click movies above to add them to your rating list.")
    else:
        st.markdown(f"##### 🎬 Rate your movies ({len(selected_movies_df)} selected)")
        st.caption("⭐ 1 = Hated it · 3 = OK · 5 = Loved it · 0 = Haven't seen")

        user_ratings = {}
        demo_list = selected_movies_df.to_dict("records")
        for row_start in range(0, len(demo_list), 4):
            cols = st.columns(4)
            for col_idx, movie in enumerate(demo_list[row_start:row_start + 4]):
                with cols[col_idx]:
                    title = movie["title"]
                    genres = movie.get("genres", "")
                    st.markdown(f"**{title}**")
                    if genres:
                        st.caption(str(genres)[:45])
                    rating = st.slider(
                        f"Rate",
                        0, 5, 0,
                        key=f"try_{movie['movieId']}",
                        label_visibility="collapsed",
                    )
                    if rating > 0:
                        user_ratings[movie["movieId"]] = rating

    if len(selected_movies_df) == 0:
        user_ratings = {}

    n_rated = len(user_ratings) if 'user_ratings' in dir() else 0
    if n_rated > 0:
        st.markdown(f"---")
        st.markdown(f"✅ You've rated **{n_rated}** movies. {'**Rate at least 5** to get recommendations.' if n_rated < 5 else '**Ready!** Click below.'}")

    if st.button("🚀 Get My Recommendations", key="try_recommend", type="primary",
                  disabled=(n_rated < 3)):
        if n_rated < 3:
            st.warning("Please rate at least 3 movies first.")
        else:
            with st.spinner("🧠 Building your taste profile..."):
                genre_columns = list(features.columns)
                profile = np.zeros(len(genre_columns), dtype=np.float32)

                rated_movie_ids = list(user_ratings.keys())
                for mid, rating in user_ratings.items():
                    movie_row = movies[movies["movieId"] == mid]
                    if len(movie_row) > 0:
                        for gi, g in enumerate(genre_columns):
                            if g in movie_row.columns:
                                profile[gi] += rating * float(movie_row[g].iloc[0])

                if profile.max() > 0:
                    profile = profile / profile.max()

                fake_ratings = pd.DataFrame([
                    {"movieId": mid, "rating": r} for mid, r in user_ratings.items()
                ])
                radar_fig = build_genre_radar(fake_ratings, "Your Profile")

                col_radar, col_stats = st.columns([1, 1])
                with col_radar:
                    if radar_fig:
                        st.markdown("##### 📊 Your Genre Profile")
                        st.plotly_chart(radar_fig, width="stretch")

                with col_stats:
                    st.markdown("##### 📈 Your Stats")
                    st.metric("Movies Rated", n_rated)
                    avg = sum(user_ratings.values()) / n_rated
                    st.metric("Your Average Rating", f"{avg:.1f} ⭐")
                    genre_scores = {}
                    for mid, rating in user_ratings.items():
                        m = movies[movies["movieId"] == mid]
                        if len(m) > 0:
                            for g in str(m["genres"].iloc[0]).split("|"):
                                genre_scores[g] = genre_scores.get(g, 0) + rating
                    if genre_scores:
                        fav = max(genre_scores, key=genre_scores.get)
                        st.metric("Your Favourite Genre", fav)

                st.markdown("---")

                recs = get_content_recommendation(
                    profile.reshape(1, -1), n_movies=30, direct=True
                )

                recs = recs[~recs["movieId"].isin(rated_movie_ids)]
                recs = recs.sort_values(
                    ["weightedVoteAverage", "popularity"], ascending=False
                ).head(12)

                st.markdown("### 🎬 Recommended Just For You")
                st.caption("Based on your personal taste profile")
                render_movie_cards(recs)
