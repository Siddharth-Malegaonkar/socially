"""Collect a bounded sample of current public channel and video data."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data_collection.youtube_api import (
    channel_record, create_youtube_client, fetch_video_resources,
    resolve_channel, video_record,
)
from src.utils.validators import validate_video_limit
from src.config import RAW_YOUTUBE_DIR

RAW_DIR = RAW_YOUTUBE_DIR
CHANNEL_COLUMNS = [
    "channel_id", "channel_name", "channel_created_at", "subscriber_count",
    "subscriber_count_hidden", "total_views", "video_count",
    "uploads_playlist_id", "collected_at",
]
VIDEO_COLUMNS = [
    "video_id", "channel_id", "title", "description", "tags", "category_id",
    "published_at", "duration", "views", "likes", "comments_count", "collected_at",
]


def collect(channels: list[str], limit: int = 30, output_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect a small sample and merge it into dedicated CSVs, never INvideos.csv."""
    if not channels:
        raise ValueError("Provide at least one handle or channel ID.")
    validate_video_limit(limit)
    youtube = create_youtube_client()
    collected_at = datetime.now(timezone.utc).isoformat()
    channel_rows, video_rows = [], []
    for identifier in channels:
        resource = resolve_channel(youtube, identifier)
        channel = channel_record(resource, collected_at)
        channel_rows.append(channel)
        playlist_id = channel.get("uploads_playlist_id")
        if playlist_id and limit:
            videos = fetch_video_resources(youtube, playlist_id, limit=limit)
            video_rows.extend(video_record(v, channel["channel_id"], collected_at) for v in videos)

    channel_df = pd.DataFrame(channel_rows, columns=CHANNEL_COLUMNS).drop_duplicates("channel_id", keep="last")
    video_df = pd.DataFrame(video_rows, columns=VIDEO_COLUMNS).drop_duplicates("video_id", keep="last")
    output_dir.mkdir(parents=True, exist_ok=True)
    _merge_csv(output_dir / "channels.csv", channel_df, CHANNEL_COLUMNS, "channel_id")
    _merge_csv(output_dir / "channel_videos.csv", video_df, VIDEO_COLUMNS, "video_id")
    return channel_df, video_df


def _merge_csv(path: Path, current: pd.DataFrame, columns: list[str], key: str) -> None:
    if path.exists():
        previous = pd.read_csv(path, dtype=str)
        combined = pd.concat([previous, current.astype("string")], ignore_index=True)
        combined = combined.drop_duplicates(subset=[key], keep="last")
    else:
        combined = current
    combined.reindex(columns=columns).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channels", nargs="+", help="YouTube handles (for example @mkbhd) or channel IDs")
    parser.add_argument("--limit", type=int, default=30, help="Maximum recent videos per channel (default: 30)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    channels, videos = collect(args.channels, limit=args.limit)
    print(f"Collected {len(channels)} channels and {len(videos)} videos.")
    print(f"Saved to {RAW_DIR / 'channels.csv'} and {RAW_DIR / 'channel_videos.csv'}")
    print("Refresh or delete this temporary API data within 30 days.")


if __name__ == "__main__":
    main()

