"""Tests for public YouTube data preprocessing and health observations."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.preprocessing.channel_preprocessing import channel_observations, preprocess, recommendations


def test_unavailable_counts_remain_missing_and_hidden_subscribers():
    channels = pd.DataFrame([{"channel_id": "c1", "channel_name": "Hidden", "subscriber_count": None}])
    videos = pd.DataFrame([{"video_id": "v1", "channel_id": "c1", "views": None, "likes": 0, "comments_count": None, "published_at": "2026-01-01T00:00:00Z"}])
    clean_channels, clean_videos = preprocess(channels, videos, now=pd.Timestamp("2026-01-02", tz="UTC"))
    assert pd.isna(clean_channels.loc[0, "subscriber_count"])
    assert pd.isna(clean_videos.loc[0, "views"])
    assert clean_videos.loc[0, "likes"] == 0


def test_zero_views_not_treated_as_missing():
    channels = pd.DataFrame([{"channel_id": "c1", "channel_name": "Zero"}])
    videos = pd.DataFrame([{"video_id": "v1", "channel_id": "c1", "views": 0, "published_at": "2026-01-01T00:00:00Z"}])
    _, clean_videos = preprocess(channels, videos, now=pd.Timestamp("2026-01-02", tz="UTC"))
    assert clean_videos.loc[0, "views"] == 0


def test_inactive_channel_recommendation():
    channels = pd.DataFrame([{"channel_id": "c1", "channel_name": "Old"}])
    dates = pd.date_range("2025-01-01", periods=5, freq="10D", tz="UTC")
    videos = pd.DataFrame([{"video_id": str(i), "channel_id": "c1", "views": 10, "published_at": d} for i, d in enumerate(dates)])
    obs = channel_observations(channels, videos).iloc[0]
    assert any("over 90 days" in note for note in recommendations(obs))


def test_insufficient_history_returns_caveat():
    channels = pd.DataFrame([{"channel_id": "c1", "channel_name": "New"}])
    videos = pd.DataFrame([{"video_id": "v1", "channel_id": "c1", "views": 5, "published_at": "2026-01-01T00:00:00Z"}])
    obs = channel_observations(channels, videos).iloc[0]
    assert not obs["history_sufficient_for_summary"]
    assert "larger" in recommendations(obs)[0]


def test_empty_subscriber_field_is_available_for_hidden_indicator():
    channels = pd.DataFrame([{"channel_id": "c1", "channel_name": "Hidden", "subscriber_count": None, "subscriber_count_hidden": True}])
    videos = pd.DataFrame(columns=["video_id", "channel_id", "views", "published_at"])
    clean, _ = preprocess(channels, videos)
    summary = channel_observations(clean, videos)
    assert pd.isna(summary.iloc[0]["subscriber_count"])

