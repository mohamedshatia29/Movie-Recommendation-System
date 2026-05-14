"""
TMDB API client for enriching movie metadata with posters, runtime, etc.
"""

import os
import time
from typing import Any, Dict, Optional

import requests


class TMDBClient:
    """Minimal TMDB API v3 client with retry logic."""

    BASE_URL = "https://api.themoviedb.org/3"
    IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

    def __init__(
        self,
        api_token: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        self.token = api_token or os.environ.get("TMDB_API_TOKEN")
        if not self.token:
            raise EnvironmentError(
                "TMDB API token not found. Set the TMDB_API_TOKEN environment "
                "variable or pass 'api_token' explicitly.\n"
                "Get a free token at https://www.themoviedb.org/settings/api"
            )
        self.headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {self.token}",
        }
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _get(self, endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        """Send a GET request with automatic retry on rate-limit or server errors."""
        url = f"{self.BASE_URL}{endpoint}"
        for attempt in range(1, self.max_retries + 1):
            response = requests.get(url, headers=self.headers, params=params, timeout=15)
            if response.status_code == 200:
                return response.json()
            if response.status_code == 429 or response.status_code >= 500:
                wait = self.retry_delay * (2 ** (attempt - 1))
                time.sleep(wait)
                continue
            response.raise_for_status()
        raise requests.HTTPError(f"TMDB request failed after {self.max_retries} retries: {url}")

    def get_external_ids(self, tmdb_id: int) -> Dict[str, Any]:
        """Fetch external IDs (IMDB, etc.) for a movie."""
        return self._get(f"/movie/{tmdb_id}/external_ids")

    def get_tmdb_id_from_imdb(self, imdb_id: str) -> Optional[int]:
        """Look up a TMDB ID from an IMDB ID like 'tt0137523'."""
        if not str(imdb_id).startswith("tt"):
            imdb_id = f"tt{str(imdb_id).zfill(7)}"
        try:
            data = self._get(f"/movie/{imdb_id}/external_ids")
            return data.get("id")
        except Exception:
            return None

    def get_imdb_id_from_tmdb(self, tmdb_id: int) -> Optional[str]:
        """Look up an IMDB ID from a TMDB ID."""
        try:
            data = self._get(f"/movie/{tmdb_id}/external_ids")
            return data.get("imdb_id")
        except Exception:
            return None

    def get_movie_details(self, tmdb_id: Optional[int] = None, imdb_id: Optional[str] = None) -> Dict[str, Any]:
        """Fetch movie metadata (poster, runtime, popularity, etc.)."""
        if tmdb_id is None and imdb_id is None:
            raise ValueError("Provide either tmdb_id or imdb_id.")

        lookup = tmdb_id if tmdb_id else imdb_id
        if imdb_id and not str(imdb_id).startswith("tt"):
            lookup = f"tt{str(imdb_id).zfill(7)}"

        try:
            data = self._get(f"/movie/{lookup}", params={"language": "en-US"})
            poster = data.get("poster_path")
            return {
                "original_language": data.get("original_language"),
                "popularity": data.get("popularity"),
                "runtime": data.get("runtime"),
                "release_date": data.get("release_date"),
                "poster_path": f"{self.IMAGE_BASE}{poster}" if poster else None,
                "vote_average": data.get("vote_average"),
                "vote_count": data.get("vote_count"),
            }
        except Exception:
            return {
                "original_language": None,
                "popularity": None,
                "runtime": None,
                "release_date": None,
                "poster_path": None,
                "vote_average": None,
                "vote_count": None,
            }
