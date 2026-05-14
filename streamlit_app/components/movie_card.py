"""
movie_card.py
=============
Premium movie card component with TMDB poster integration,
embedded trailers, cast photos, and IMDb links.
"""

import pandas as pd
import streamlit as st

from tmdb_service import (
    get_poster_url, get_trailer_url, get_cast,
    get_overview, has_api_key, PLACEHOLDER_POSTER,
)


def _get_imdb_url(row) -> str:
    """Build IMDb URL from imdbId if available."""
    imdb_id = row.get("imdbId", None)
    if imdb_id and pd.notna(imdb_id):
        return f"https://www.imdb.com/title/tt{int(imdb_id):07d}/"
    return ""


def render_movie_cards(
    movies_df: pd.DataFrame,
    header: str = "",
    show_rating: bool = False,
    rating_column: str = "rating",
    max_cards: int = 20,
    image_width: int = 130,
    image_height: int = 190,
) -> None:
    """Render a grid of movie cards with posters, ratings, and IMDb links."""
    df = movies_df.head(max_cards)

    if header:
        st.markdown(f"### {header}")

    use_tmdb = has_api_key()
    cols_per_row = 4 if use_tmdb else 5

    rows = [df.iloc[i:i+cols_per_row] for i in range(0, len(df), cols_per_row)]

    for row_df in rows:
        cols = st.columns(cols_per_row)
        for col_idx, (_, row) in enumerate(row_df.iterrows()):
            with cols[col_idx]:
                title = row.get("title", "Unknown")
                genres = row.get("genres", "")
                imdb_url = _get_imdb_url(row)
                wva = row.get("weightedVoteAverage", 0)
                tmdb_id = row.get("tmdbId", None)

                if use_tmdb and tmdb_id and pd.notna(tmdb_id):
                    poster_url = get_poster_url(int(tmdb_id), size="w200")
                    st.image(poster_url, width=image_width)
                else:
                    st.image(PLACEHOLDER_POSTER, width=image_width)

                st.markdown(f"**{title}**")

                if genres and pd.notna(genres):
                    genre_str = str(genres)
                    if len(genre_str) > 35:
                        genre_str = genre_str[:32] + "..."
                    st.caption(genre_str)

                if show_rating and rating_column in df.columns:
                    rating = row.get(rating_column, "")
                    if pd.notna(rating):
                        st.markdown(f"⭐ **{rating:.1f}**")
                elif wva and pd.notna(wva):
                    st.markdown(f"⭐ {wva:.2f}")

                if imdb_url:
                    st.markdown(f"[🔗 IMDb]({imdb_url})")


def render_movie_detail(row: pd.Series) -> None:
    """Render an expanded movie detail view with trailer and cast.

    This is the detail view shown when a user clicks/selects a specific movie.
    """
    title = row.get("title", "Unknown")
    tmdb_id = row.get("tmdbId", None)
    imdb_url = _get_imdb_url(row)
    use_tmdb = has_api_key() and tmdb_id and pd.notna(tmdb_id)

    col_poster, col_info = st.columns([1, 2])

    with col_poster:
        if use_tmdb:
            poster_url = get_poster_url(int(tmdb_id), size="w342")
            st.image(poster_url, width=220)
        else:
            st.image(PLACEHOLDER_POSTER, width=220)

    with col_info:
        st.markdown(f"## {title}")

        genres = row.get("genres", "")
        if genres and pd.notna(genres):
            genre_pills = " · ".join(str(genres).split("|"))
            st.markdown(f"🎭 {genre_pills}")

        wva = row.get("weightedVoteAverage", 0)
        if wva and pd.notna(wva):
            stars = "⭐" * min(int(round(wva)), 5)
            st.markdown(f"{stars} **{wva:.2f}** / 5.0")

        runtime = row.get("runtime", None)
        if runtime and pd.notna(runtime):
            st.markdown(f"⏱️ {int(runtime)} minutes")

        release = row.get("release_date", None)
        if release and pd.notna(release):
            st.markdown(f"📅 {str(release)[:10]}")

        if imdb_url:
            st.markdown(f"[🔗 View on IMDb]({imdb_url})")

        if use_tmdb:
            overview = get_overview(int(tmdb_id))
            if overview:
                st.markdown("---")
                st.markdown(f"📖 *{overview}*")

    if use_tmdb:
        trailer_url = get_trailer_url(int(tmdb_id))
        if trailer_url:
            st.markdown("### 🎬 Trailer")
            st.video(trailer_url)

    if use_tmdb:
        cast = get_cast(int(tmdb_id), limit=5)
        if cast:
            st.markdown("### 👥 Cast")
            cast_cols = st.columns(min(len(cast), 5))
            for i, person in enumerate(cast):
                with cast_cols[i]:
                    if person["photo"]:
                        st.image(person["photo"], width=100)
                    st.markdown(f"**{person['name']}**")
                    st.caption(person["character"])
