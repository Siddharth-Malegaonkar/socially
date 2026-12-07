"""Check YouTube Data API access for the public @mkbhd channel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data_collection.youtube_api import YouTubeAPIError, channel_record, create_youtube_client, resolve_channel


def main() -> int:
    try:
        channel = resolve_channel(create_youtube_client(), "@mkbhd")
        data = channel_record(channel, "not-stored")
    except YouTubeAPIError as exc:
        print(f"YouTube API check failed: {exc}")
        return 1
    print(f"Channel: {data['channel_name']}")
    print(f"Channel ID: {data['channel_id']}")
    print(f"Subscribers: {'Hidden or unavailable' if data['subscriber_count'] is None else data['subscriber_count']}")
    print(f"Total views: {data['total_views'] if data['total_views'] is not None else 'Unavailable'}")
    print(f"Video count: {data['video_count'] if data['video_count'] is not None else 'Unavailable'}")
    print("Connection successful.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

