"""Application-facing helpers for current public YouTube channel snapshots."""

from datetime import datetime, timezone

from src.data_collection.youtube_api import channel_record, create_youtube_client, fetch_video_resources, resolve_channel, video_record


def fetch_channel_snapshot(identifier: str, video_limit: int = 30) -> tuple[dict, list[dict]]:
    """Fetch one public channel and a bounded set of recent upload details."""
    youtube = create_youtube_client()
    resource = resolve_channel(youtube, identifier)
    collected_at = datetime.now(timezone.utc).isoformat()
    channel = channel_record(resource, collected_at)
    playlist = channel.get("uploads_playlist_id")
    video_resources = fetch_video_resources(youtube, playlist, video_limit) if playlist else []
    videos = [video_record(item, channel["channel_id"], collected_at) for item in video_resources]
    return channel, videos
