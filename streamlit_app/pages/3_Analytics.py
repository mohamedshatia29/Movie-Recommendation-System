"""
3_Analytics.py
==============
Analytics dashboard with visualisations of movies and ratings data.

Bug fixes from original:
- Added missing `import pandas as pd` (was causing NameError on pd.merge)
- Improved chart aesthetics and added more visualisations
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from wordcloud import WordCloud

from data_loader import (
    get_data_source_label,
    load_genre_ratings_summary,
    load_movies,
    load_ratings,
    load_ratings_summary,
)
from components.mode_toggle import resolve_light_mode

light_mode = resolve_light_mode(key_prefix="analysis_")
ALL_GENRES_LABEL = "All Genres"


@st.cache_data(show_spinner=False)
def _explode_genres(genres_series: pd.Series) -> pd.Series:
    """Explode pipe-separated genre strings into one genre per row."""
    return genres_series.astype(str).str.split("|").explode()


@st.cache_data(show_spinner=False)
def _wordcloud_text(all_genres: pd.Series) -> str:
    """Prepare text input for genre word cloud."""
    return " ".join(all_genres.dropna().tolist())


@st.cache_data(show_spinner=False)
def _ratings_hist_sample(ratings_df: pd.DataFrame, max_rows: int = 1_000_000) -> pd.Series:
    """Sample ratings for faster histogram rendering on very large datasets."""
    n_rows = len(ratings_df)
    if n_rows <= max_rows:
        return ratings_df["rating"]
    return ratings_df["rating"].sample(n=max_rows, random_state=42)


@st.cache_data(show_spinner=False)
def _top_rated_movie_stats(ratings_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return top movie rating counts and average ratings for those movies."""
    top_counts = ratings_df.groupby("movieId").size().sort_values(ascending=False).head(10)
    top_avg = ratings_df.groupby("movieId")["rating"].mean().loc[top_counts.index]
    return top_counts, top_avg


@st.cache_data(show_spinner=False)
def _genre_avg_ratings(ratings_df: pd.DataFrame, movies_df: pd.DataFrame) -> pd.Series:
    """Compute average rating per genre."""
    merged = pd.merge(
        ratings_df[["movieId", "rating"]],
        movies_df[["movieId", "genres"]],
        on="movieId",
        how="inner",
    )
    merged["genres"] = merged["genres"].astype(str).str.split("|")
    exploded = merged.explode("genres")
    return exploded.groupby("genres")["rating"].mean().sort_values(ascending=False)

movies = load_movies()
if movies is None:
    st.session_state["analysis_heavy_mode_unlocked"] = False
    st.session_state["analysis_light_mode_override"] = True
    st.stop()

ratings = None
load_full_analytics = False
if not light_mode:
    load_full_analytics = st.toggle(
        "Load full ratings analytics",
        value=False,
        help="Enables heavy 32M-rating analytics sections. Keep OFF for faster page refresh.",
    )
    if load_full_analytics:
        ratings = load_ratings()
        if ratings is None:
            st.session_state["analysis_heavy_mode_unlocked"] = False
            st.session_state["analysis_light_mode_override"] = True

st.title("📊 Analysis of Movies and Ratings")
st.caption(f"Data source: {get_data_source_label()}")

ratings_summary = load_ratings_summary()
genre_ratings_summary = load_genre_ratings_summary()
all_genres = _explode_genres(movies["genres"])
unique_genres = sorted(all_genres.dropna().unique())
selected_genre = st.session_state.get("analytics_genre_select", ALL_GENRES_LABEL)
kpi_movies_count = len(movies)
if selected_genre and selected_genre != ALL_GENRES_LABEL:
    kpi_movies_count = int(
        movies["genres"].str.contains(selected_genre, na=False, regex=False).sum()
    )

# ── Quick Stats ──
st.header("🔍 Quick Stats")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Movies", f"{kpi_movies_count:,}")
with col2:
    if selected_genre and selected_genre != ALL_GENRES_LABEL and genre_ratings_summary is not None:
        row = genre_ratings_summary[genre_ratings_summary["genre"] == selected_genre]
        total_ratings_value = (
            f"{int(row.iloc[0]['total_ratings']):,}" if not row.empty else "—"
        )
    elif ratings is not None:
        total_ratings_value = f"{len(ratings):,}"
    elif ratings_summary is not None:
        total_ratings_value = f"{int(ratings_summary['total_ratings']):,}"
    else:
        total_ratings_value = "—"
    st.metric("Total Ratings", total_ratings_value)
with col3:
    if selected_genre and selected_genre != ALL_GENRES_LABEL and genre_ratings_summary is not None:
        row = genre_ratings_summary[genre_ratings_summary["genre"] == selected_genre]
        unique_users_value = (
            f"{int(row.iloc[0]['unique_users']):,}" if not row.empty else "—"
        )
    elif ratings is not None:
        unique_users_value = f"{ratings['userId'].nunique():,}"
    elif ratings_summary is not None:
        unique_users_value = f"{int(ratings_summary['unique_users']):,}"
    else:
        unique_users_value = "—"
    st.metric("Unique Users", unique_users_value)
with col4:
    if selected_genre and selected_genre != ALL_GENRES_LABEL and genre_ratings_summary is not None:
        row = genre_ratings_summary[genre_ratings_summary["genre"] == selected_genre]
        avg_rating = f"{float(row.iloc[0]['avg_rating']):.2f}" if not row.empty else "—"
    elif ratings is not None:
        avg_rating = f"{ratings['rating'].mean():.2f}"
    elif ratings_summary is not None:
        avg_rating = f"{float(ratings_summary['avg_rating']):.2f}"
    else:
        avg_rating = "—"
    st.metric("Avg Rating", avg_rating)

# ── Genre Word Cloud ──
st.markdown("---")
st.header("🎭 Genre Word Cloud")
wordcloud = WordCloud(
    width=1000,
    height=400,
    background_color="#0E1117",
    colormap="Reds",
    max_words=100,
).generate(_wordcloud_text(all_genres))

fig, ax = plt.subplots(figsize=(12, 5))
ax.imshow(wordcloud.to_image(), interpolation="bilinear")
ax.axis("off")
st.pyplot(fig)
plt.close(fig)

# ── Ratings-dependent sections ──
if ratings is None:
    st.markdown("---")
    if light_mode:
        st.info(
            "Ratings-heavy analytics are unavailable in lite mode. "
            "Disable lite mode in the sidebar to unlock full analytics."
        )
    else:
        st.info(
            "Full mode is enabled. Turn on 'Load full ratings analytics' to run heavy sections."
        )
else:
    # ── Ratings Distribution ──
    st.markdown("---")
    st.header("⭐ Ratings Distribution")
    st.caption("Using a representative sample for faster rendering.")
    fig, ax = plt.subplots(figsize=(10, 5))
    rating_values = _ratings_hist_sample(ratings)
    sns.histplot(rating_values, bins=10, kde=True, ax=ax, color="#E50914")
    ax.set_title("Distribution of Ratings", fontweight="bold")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)
    plt.close(fig)

    # ── Top 10 Most Rated Movies ──
    st.markdown("---")
    st.header("🏆 Top 10 Most Rated Movies")
    top_rated, top_avg = _top_rated_movie_stats(ratings)
    top_titles = movies.set_index("movieId").loc[top_rated.index, "title"]

    for idx, (title, count, avg) in enumerate(
        zip(top_titles, top_rated, top_avg), 1
    ):
        st.write(
            f"**{idx}. {title}** — {count:,} ratings, "
            f"Average: {avg:.2f} ⭐"
        )

    # ── Average Rating by Genre ──
    st.markdown("---")
    st.header("🎥 Average Rating by Genre")
    genre_avg = _genre_avg_ratings(ratings, movies)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(x=genre_avg.values, y=genre_avg.index, ax=ax, palette="Reds_r")
    ax.set_title("Average Rating by Genre", fontweight="bold")
    ax.set_xlabel("Average Rating")
    ax.set_ylabel("Genre")
    st.pyplot(fig)
    plt.close(fig)

# ── Genre Explorer (always available) ──
st.markdown("---")
st.header("🔎 Explore Movies by Genre")
selected_genre_display = st.selectbox(
    "Choose a Genre",
    [ALL_GENRES_LABEL] + unique_genres,
    index=([ALL_GENRES_LABEL] + unique_genres).index(selected_genre)
    if (selected_genre in ([ALL_GENRES_LABEL] + unique_genres))
    else 0,
    key="analytics_genre_select",
)

if selected_genre_display == ALL_GENRES_LABEL:
    filtered_movies = movies.sort_values("weightedVoteAverage", ascending=False)
    st.write(f"**{len(filtered_movies):,}** movies across **all genres**:")
else:
    filtered_movies = movies[
        movies["genres"].str.contains(selected_genre_display, na=False, regex=False)
    ]
    st.write(f"**{len(filtered_movies):,}** movies in the genre **{selected_genre_display}**:")
st.dataframe(
    filtered_movies[["title", "genres", "weightedVoteAverage", "popularity"]]
    .sort_values("weightedVoteAverage", ascending=False)
    .head(100),
    width="stretch",
)
