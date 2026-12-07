"""Preprocessing and descriptive analysis for newly collected channel data.

Statistics displayed here are ephemeral summaries of the current public snapshot.
They must not be persisted beyond the API policy refresh window without approval.
"""

from __future__ import annotations

import pandas as pd


def preprocess(channels: pd.DataFrame, videos: pd.DataFrame, now: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean schema, retain unavailable stats as NA, and add transient video age."""
    channels = channels.copy().drop_duplicates("channel_id", keep="last")
    videos = videos.copy().drop_duplicates("video_id", keep="last")
    for col in ("subscriber_count", "total_views", "video_count"):
        if col in channels:
            channels[col] = pd.to_numeric(channels[col], errors="coerce")
    for col in ("views", "likes", "comments_count", "category_id"):
        if col in videos:
            videos[col] = pd.to_numeric(videos[col], errors="coerce")
    for col in ("channel_created_at", "collected_at"):
        if col in channels:
            channels[col] = pd.to_datetime(channels[col], utc=True, errors="coerce")
    for col in ("published_at", "collected_at"):
        if col in videos:
            videos[col] = pd.to_datetime(videos[col], utc=True, errors="coerce")
    if "tags" in videos:
        videos["tags"] = videos["tags"].apply(_parse_tags)
    if "description" in videos:
        videos["description"] = videos["description"].fillna("")
    now = now or pd.Timestamp.now(tz="UTC")
    if "published_at" in videos:
        videos["video_age_days"] = (now - videos["published_at"]).dt.total_seconds() / 86400
    return channels, videos


def _parse_tags(value):
    if isinstance(value, list):
        return value
    if pd.isna(value) or value == "":
        return []
    # CSV-serialized Python list is parsed conservatively without eval.
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        import ast
        try:
            parsed = ast.literal_eval(value)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, SyntaxError):
            return []
    return [str(value)]


def channel_observations(channels: pd.DataFrame, videos: pd.DataFrame, min_history: int = 5) -> pd.DataFrame:
    """Build current-snapshot descriptive observations (no composite score)."""
    now = pd.Timestamp.now(tz="UTC")
    records = []
    for _, channel in channels.iterrows():
        subset = videos[videos["channel_id"] == channel["channel_id"]].copy()
        if "published_at" in subset:
            subset["published_at"] = pd.to_datetime(subset["published_at"], utc=True, errors="coerce")
            subset = subset.dropna(subset=["published_at"]).sort_values("published_at")
            dates = subset["published_at"].dropna().sort_values()
        else:
            dates = pd.Series([], dtype="datetime64[ns, UTC]")
        gaps = dates.diff().dt.total_seconds().dropna() / 86400
        age_days = (now - dates.max()).total_seconds() / 86400 if len(dates) else None
        record = {
            "channel_id": channel["channel_id"],
            "channel_name": channel.get("channel_name"),
            "videos_observed": len(subset),
            "subscriber_count": channel.get("subscriber_count"),
            "views_per_video_median": subset["views"].median() if "views" in subset else None,
            "views_per_video_mean": subset["views"].mean() if "views" in subset else None,
            "likes_per_video_median": subset["likes"].median() if "likes" in subset else None,
            "comments_per_video_median": subset["comments_count"].median() if "comments_count" in subset else None,
            "recent_video_age_days": age_days,
            "median_days_between_observed_uploads": gaps.median() if len(gaps) else None,
            "history_sufficient_for_summary": len(subset) >= min_history,
            "disclosure": "Descriptive observations from current public API snapshot; not a validated health score.",
        }
        records.append(record)
    return pd.DataFrame(records)


def recommendations(observation: pd.Series) -> list[str]:
    """Return cautious action suggestions supported by current observations."""
    notes = []
    if not observation.get("history_sufficient_for_summary", False):
        return ["Collect a larger recent-video sample before comparing performance or upload patterns."]
    age = observation.get("recent_video_age_days")
    if pd.notna(age) and age > 90:
        notes.append("The latest observed upload is over 90 days old; consider publishing an update if the channel is intended to be active.")
    cadence = observation.get("median_days_between_observed_uploads")
    if pd.notna(cadence) and cadence > 30:
        notes.append("Observed upload gaps are long; consider a cadence that is sustainable for your audience and workflow.")
    views = observation.get("views_per_video_median")
    if pd.notna(views) and views == 0:
        notes.append("The sample has zero reported median views; verify that the sampled videos and statistics are available.")
    if not notes:
        notes.append("Use the recent-video table to compare topics and formats, then review changes in YouTube Studio for your own channel.")
    return notes
