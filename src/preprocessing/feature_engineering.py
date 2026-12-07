"""
build.py
--------
Feature engineering for the YouTube engagement-rate prediction model.

Target (Option 4):
  engagement_rate = likes / views
  â†’ tells creators how engaging their content is, not just how viral

  We predict log10(engagement_rate + 1e-6) to keep the scale manageable
  and handle edge-case zeros.

ALL features are derived from information available at or before a video
first appears on the trending page â€” no future engagement data is used.

Numeric features:
  days_to_trend         â€“ days from publish to first trending date
  publish_hour          â€“ hour of day (0â€“23)
  publish_dayofweek     â€“ 0=Monday â€¦ 6=Sunday
  publish_month         â€“ 1â€“12
  title_len             â€“ character length of title
  title_word_count      â€“ space-separated word count
  tag_count             â€“ number of pipe-separated tags (0 if no tags)
  has_tags              â€“ 1 if any tags present, else 0
  description_len       â€“ character length of description (0 if missing)
  comments_disabled     â€“ 1 / 0
  ratings_disabled      â€“ 1 / 0

  Channel-level historical features (computed from training data only):
  channel_median_eng    â€“ median engagement rate for this channel (train split)
  channel_video_count   â€“ how many videos this channel has in the dataset

Categorical:
  category_name         â€“ human-readable category string

Secondary targets (kept in DataFrame for analysis):
  log_views             â€“ log10(views)  [kept from original model]
  engagement_rate       â€“ raw likes / views ratio
  log_engagement        â€“ log10(engagement_rate + 1e-6)  â† primary target
"""

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame, channel_stats: pd.DataFrame = None) -> pd.DataFrame:
    """
    Accept the cleaned DataFrame from load.py.

    channel_stats: optional pre-computed per-channel stats (pass training-set
    stats when transforming the test set to avoid leakage).  If None, stats
    are computed from df itself (use only during training).

    Returns a new DataFrame with engineered features + target columns.
    """
    feat = df.copy()

    # â”€â”€ Primary target: engagement rate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # engagement_rate = likes / views (both always >= 0 in this dataset)
    feat["engagement_rate"] = feat["likes"] / feat["views"].clip(lower=1)

    # Log-transform for normality (add small epsilon to handle 0-like rows)
    feat["log_engagement"] = np.log10(feat["engagement_rate"].clip(lower=1e-6))

    # Secondary target kept for reference
    feat["log_views"] = np.log10(feat["views"].clip(lower=1))

    # â”€â”€ Time-gap feature â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    trending_naive = feat["trending_date"].dt.tz_localize(None)
    publish_naive = feat["publish_time"].dt.tz_localize(None)
    feat["days_to_trend"] = (
        (trending_naive - publish_naive).dt.total_seconds() / 86_400
    ).clip(lower=0)

    # â”€â”€ Publish-time features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    feat["publish_hour"] = feat["publish_time"].dt.hour
    feat["publish_dayofweek"] = feat["publish_time"].dt.dayofweek
    feat["publish_month"] = feat["publish_time"].dt.month

    # â”€â”€ Title features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    feat["title_len"] = feat["title"].str.len().fillna(0).astype(int)
    feat["title_word_count"] = feat["title"].str.split().str.len().fillna(0).astype(int)

    # â”€â”€ Tag features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    feat["tag_count"] = feat["tags"].apply(
        lambda t: len([x for x in str(t).split("|") if x.strip()]) if t else 0
    )
    feat["has_tags"] = (feat["tag_count"] > 0).astype(int)

    # â”€â”€ Description feature â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    feat["description_len"] = feat["description"].str.len().fillna(0).astype(int)

    # â”€â”€ Boolean flags â†’ int â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    feat["comments_disabled"] = feat["comments_disabled"].astype(int)
    feat["ratings_disabled"] = feat["ratings_disabled"].astype(int)

    # â”€â”€ Channel-level historical features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # These are computed from the training set and then joined â€” no leakage.
    if channel_stats is None:
        # Called during training: compute from this DataFrame
        stats = (
            feat.groupby("channel_title")["engagement_rate"]
            .agg(channel_median_eng="median", channel_video_count="count")
            .reset_index()
        )
    else:
        stats = channel_stats

    # Compute fallback BEFORE merging so it's always defined even if all
    # channels in this DataFrame are unseen (e.g. brand-new test channels).
    global_median_eng = float(stats["channel_median_eng"].median())
    if np.isnan(global_median_eng):
        global_median_eng = 0.01   # hard fallback for pathological edge cases

    feat = feat.merge(stats, on="channel_title", how="left")

    # Fill unseen channels with training-set global median
    feat["channel_median_eng"] = feat["channel_median_eng"].fillna(global_median_eng)
    feat["channel_video_count"] = feat["channel_video_count"].fillna(1)

    return feat, stats


# â”€â”€ Feature lists â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

NUMERIC_FEATURES = [
    "days_to_trend",
    "publish_hour",
    "publish_dayofweek",
    "publish_month",
    "title_len",
    "title_word_count",
    "tag_count",
    "has_tags",
    "description_len",
    "comments_disabled",
    "ratings_disabled",
    "channel_median_eng",
    "channel_video_count",
]

CATEGORICAL_FEATURES = ["category_name"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "log_engagement"            # primary regression target
TARGET_LABEL = "Engagement Rate"     # human-readable


if __name__ == "__main__":
    from src.preprocessing.video_preprocessing import load_clean

    df = load_clean(save=False)
    feat, _ = build_features(df)
    print(feat[ALL_FEATURES + [TARGET]].describe())
    print("\nMissing values in feature matrix:")
    print(feat[ALL_FEATURES + [TARGET]].isnull().sum())
    print(f"\nEngagement rate stats:")
    print(feat["engagement_rate"].describe())

