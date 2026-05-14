"""
tmdb_service.py
===============
TMDB API service for fetching movie posters, trailers, and cast info.
Uses free TMDB API with caching to minimise requests.
"""

import os
from typing import Dict, Optional

import requests
import streamlit as st

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p"
PLACEHOLDER_POSTER = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='300' height='450'>"
    "<rect width='100%' height='100%' fill='%231a1a2e'/>"
    "<text x='50%' y='48%' dominant-baseline='middle' text-anchor='middle' "
    "fill='%23e0e0e0' font-family='Arial,sans-serif' font-size='22'>No Poster</text>"
    "<text x='50%' y='56%' dominant-baseline='middle' text-anchor='middle' "
    "fill='%2399a0b3' font-family='Arial,sans-serif' font-size='14'>TMDB unavailable</text>"
    "</svg>"
)


def _get_api_key() -> Optional[str]:
    """Get TMDB API key from secrets or environment."""
    try:
        key = st.secrets.get("tmdb_api_key", None)
        if key:
            return key
    except Exception:
        pass
    return os.getenv("TMDB_API_KEY")


def has_api_key() -> bool:
    """Check if a TMDB API key is configured."""
    return _get_api_key() is not None


@st.cache_data(ttl=3600, show_spinner=False)
def get_movie_details(tmdb_id: int) -> Optional[Dict]:
    """Fetch movie details from TMDB API."""
    key = _get_api_key()
    if not key or not tmdb_id:
        return None
    try:
        url = f"{TMDB_API_BASE}/movie/{int(tmdb_id)}"
        params = {"api_key": key, "append_to_response": "videos,credits"}
        resp = requests.get(url, params=params, timeout=8)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def get_poster_url(tmdb_id, size="w300") -> str:
    """Get poster URL for a movie. Returns placeholder if unavailable."""
    try:
        tmdb_int = int(tmdb_id)
    except (TypeError, ValueError):
        tmdb_int = 0

    details = get_movie_details(tmdb_int) if tmdb_int else None
    if details and details.get("poster_path"):
        return f"{TMDB_IMAGE_BASE}/{size}{details['poster_path']}"
    return PLACEHOLDER_POSTER


def get_backdrop_url(tmdb_id, size="w1280") -> Optional[str]:
    """Get backdrop URL for a movie."""
    try:
        tmdb_int = int(tmdb_id)
    except (TypeError, ValueError):
        tmdb_int = 0
    details = get_movie_details(tmdb_int) if tmdb_int else None
    if details and details.get("backdrop_path"):
        return f"{TMDB_IMAGE_BASE}/{size}{details['backdrop_path']}"
    return None


def get_trailer_url(tmdb_id) -> Optional[str]:
    """Get YouTube trailer URL for a movie."""
    try:
        tmdb_int = int(tmdb_id)
    except (TypeError, ValueError):
        tmdb_int = 0
    details = get_movie_details(tmdb_int) if tmdb_int else None
    if not details:
        return None
    videos = details.get("videos", {}).get("results", [])
    for v in videos:
        if v.get("type") == "Trailer" and v.get("site") == "YouTube":
            return f"https://www.youtube.com/watch?v={v['key']}"
    for v in videos:
        if v.get("site") == "YouTube":
            return f"https://www.youtube.com/watch?v={v['key']}"
    return None


def get_cast(tmdb_id, limit=5) -> list:
    """Get top cast members for a movie."""
    try:
        tmdb_int = int(tmdb_id)
    except (TypeError, ValueError):
        tmdb_int = 0
    details = get_movie_details(tmdb_int) if tmdb_int else None
    if not details:
        return []
    cast = details.get("credits", {}).get("cast", [])
    result = []
    for person in cast[:limit]:
        profile_url = None
        if person.get("profile_path"):
            profile_url = f"{TMDB_IMAGE_BASE}/w185{person['profile_path']}"
        result.append({
            "name": person.get("name", ""),
            "character": person.get("character", ""),
            "photo": profile_url,
        })
    return result


def get_overview(tmdb_id) -> str:
    """Get plot overview for a movie."""
    try:
        tmdb_int = int(tmdb_id)
    except (TypeError, ValueError):
        tmdb_int = 0
    details = get_movie_details(tmdb_int) if tmdb_int else None
    if details:
        return details.get("overview", "")
    return ""
