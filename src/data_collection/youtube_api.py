"""Small, quota-conscious YouTube Data API v3 client helpers."""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from src.utils.validators import validate_channel_identifier, validate_video_limit

LOGGER = logging.getLogger(__name__)


class YouTubeAPIError(RuntimeError):
    """Raised when the YouTube API request cannot be completed."""


def create_youtube_client():
    """Build a YouTube API client without logging or exposing its API key."""
    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise YouTubeAPIError("YOUTUBE_API_KEY is missing from the environment or .env file.")
    return build("youtube", "v3", developerKey=api_key, cache_discovery=False)


def execute_with_retry(request: Any, attempts: int = 4) -> dict:
    """Execute an API request with bounded exponential retry for transient errors."""
    for attempt in range(attempts):
        try:
            return request.execute()
        except HttpError as exc:
            status = getattr(exc.resp, "status", None)
            reason = str(exc)
            if status == 403:
                if any(term in reason.lower() for term in ("quota", "dailylimit", "ratelimit")):
                    raise YouTubeAPIError("YouTube API quota or rate limit reached.") from exc
                raise YouTubeAPIError("YouTube API rejected the request; check API credentials and access.") from exc
            if status not in (408, 429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise YouTubeAPIError(f"YouTube API request failed (HTTP {status or 'unknown'}).") from exc
        except (TimeoutError, OSError) as exc:
            if attempt == attempts - 1:
                raise YouTubeAPIError("Network failure while contacting YouTube API.") from exc
        time.sleep((2**attempt) + random.random() * 0.25)
    raise YouTubeAPIError("YouTube API request failed after retries.")


def resolve_channel(youtube, identifier: str) -> dict:
    """Resolve a channel ID or public handle to its current public channel resource."""
    value = validate_channel_identifier(identifier)
    if value.startswith("@"):
        response = execute_with_retry(
            youtube.channels().list(part="snippet,statistics,contentDetails", forHandle=value)
        )
    else:
        response = execute_with_retry(
            youtube.channels().list(part="snippet,statistics,contentDetails", id=value)
        )
    items = response.get("items", [])
    if not items:
        raise YouTubeAPIError(f"No public channel was found for {value!r}.")
    return items[0]


def channel_record(resource: dict, collected_at: str) -> dict:
    """Map a channel resource to the project's stable public-data schema."""
    snippet = resource.get("snippet", {})
    stats = resource.get("statistics", {})
    details = resource.get("contentDetails", {})
    return {
        "channel_id": resource.get("id"),
        "channel_name": snippet.get("title"),
        "channel_description": snippet.get("description"),
        "channel_created_at": snippet.get("publishedAt"),
        "subscriber_count": stats.get("subscriberCount") if not stats.get("hiddenSubscriberCount") else None,
        "subscriber_count_hidden": stats.get("hiddenSubscriberCount", False),
        "total_views": stats.get("viewCount"),
        "video_count": stats.get("videoCount"),
        "uploads_playlist_id": details.get("relatedPlaylists", {}).get("uploads"),
        "collected_at": collected_at,
    }


def fetch_video_resources(youtube, playlist_id: str, limit: int = 30) -> list[dict]:
    """Fetch recent upload IDs through playlist pagination, then batch video details."""
    validate_video_limit(limit)
    video_ids: list[str] = []
    page_token = None
    while len(video_ids) < limit:
        page_size = min(50, limit - len(video_ids))
        response = execute_with_retry(
            youtube.playlistItems().list(
                part="contentDetails", playlistId=playlist_id,
                maxResults=page_size, pageToken=page_token,
            )
        )
        video_ids.extend(
            item.get("contentDetails", {}).get("videoId")
            for item in response.get("items", [])
            if item.get("contentDetails", {}).get("videoId")
        )
        page_token = response.get("nextPageToken")
        if not page_token:
            break

    resources = []
    for start in range(0, len(video_ids), 50):
        response = execute_with_retry(
            youtube.videos().list(
                part="snippet,contentDetails,statistics", id=",".join(video_ids[start:start + 50])
            )
        )
        resources.extend(response.get("items", []))
    return resources


def video_record(resource: dict, channel_id: str, collected_at: str) -> dict:
    """Map a video resource to a row, preserving unavailable statistics as null."""
    snippet = resource.get("snippet", {})
    stats = resource.get("statistics", {})
    return {
        "video_id": resource.get("id"),
        "channel_id": channel_id,
        "title": snippet.get("title"),
        "description": snippet.get("description"),
        "tags": snippet.get("tags"),
        "category_id": snippet.get("categoryId"),
        "published_at": snippet.get("publishedAt"),
        "duration": resource.get("contentDetails", {}).get("duration"),
        "views": stats.get("viewCount"),
        "likes": stats.get("likeCount"),
        "comments_count": stats.get("commentCount"),
        "collected_at": collected_at,
    }
