"""
test_features.py
----------------
Unit tests for the feature engineering pipeline.
Run with:  python -m pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

# Make src importable from tests/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing.feature_engineering import build_features, ALL_FEATURES, TARGET, NUMERIC_FEATURES


# â”€â”€ Fixtures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def make_sample_df(n=20) -> pd.DataFrame:
    """Create a minimal realistic DataFrame that mimics the cleaned dataset."""
    rng = np.random.default_rng(42)
    publish = pd.date_range("2018-01-01", periods=n, freq="3D", tz="UTC")
    trending = publish + pd.to_timedelta(rng.integers(1, 10, size=n), unit="D")

    views = rng.integers(10_000, 5_000_000, size=n)
    # likes must always be <= views (engagement_rate <= 1 in real data)
    likes = (views * rng.uniform(0.001, 0.35, size=n)).astype(int)

    return pd.DataFrame({
        "video_id":           [f"vid{i:04d}" for i in range(n)],
        "trending_date":      pd.DatetimeIndex(trending).tz_localize(None),
        "publish_time":       publish,
        "title":              [f"Video title number {i} with some words" for i in range(n)],
        "channel_title":      rng.choice(["ChanA", "ChanB", "ChanC"], size=n).tolist(),
        "category_name":      rng.choice(["Entertainment", "Music", "Comedy"], size=n).tolist(),
        "tags":               ["|".join([f"tag{j}" for j in range(rng.integers(0, 8))]) for _ in range(n)],
        "description":        ["Some description text." * rng.integers(1, 5) for _ in range(n)],
        "views":              views,
        "likes":              likes,
        "dislikes":           rng.integers(10, 5_000, size=n),
        "comment_count":      rng.integers(0, 50_000, size=n),
        "comments_disabled":  rng.choice([True, False], size=n).tolist(),
        "ratings_disabled":   rng.choice([True, False], size=n).tolist(),
    })


# â”€â”€ Tests: output shape & columns â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestBuildFeaturesOutput:

    def test_returns_tuple(self):
        df = make_sample_df()
        result = build_features(df)
        assert isinstance(result, tuple) and len(result) == 2

    def test_all_feature_columns_present(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        for col in ALL_FEATURES:
            assert col in feat.columns, f"Missing feature column: {col}"

    def test_target_column_present(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert TARGET in feat.columns

    def test_row_count_preserved(self):
        df = make_sample_df(30)
        feat, _ = build_features(df)
        assert len(feat) == 30

    def test_channel_stats_returned(self):
        df = make_sample_df()
        _, stats = build_features(df)
        assert isinstance(stats, pd.DataFrame)
        assert "channel_title" in stats.columns
        assert "channel_median_eng" in stats.columns
        assert "channel_video_count" in stats.columns


# â”€â”€ Tests: target values â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestEngagementTarget:

    def test_engagement_rate_between_0_and_1(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert feat["engagement_rate"].between(0, 1).all(), \
            "engagement_rate must be in [0, 1]"

    def test_log_engagement_is_finite(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert np.isfinite(feat[TARGET]).all(), \
            f"{TARGET} contains inf or NaN"

    def test_log_engagement_is_negative(self):
        """engagement_rate < 1 always, so log10 must be negative."""
        df = make_sample_df()
        feat, _ = build_features(df)
        assert (feat[TARGET] < 0).all(), \
            f"{TARGET} should always be negative (rate < 1)"


# â”€â”€ Tests: numeric feature sanity â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestNumericFeatures:

    def test_days_to_trend_non_negative(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert (feat["days_to_trend"] >= 0).all()

    def test_publish_hour_range(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert feat["publish_hour"].between(0, 23).all()

    def test_publish_dayofweek_range(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert feat["publish_dayofweek"].between(0, 6).all()

    def test_publish_month_range(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert feat["publish_month"].between(1, 12).all()

    def test_title_len_positive(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert (feat["title_len"] > 0).all()

    def test_tag_count_non_negative(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert (feat["tag_count"] >= 0).all()

    def test_has_tags_is_binary(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert feat["has_tags"].isin([0, 1]).all()

    def test_comments_disabled_is_binary(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert feat["comments_disabled"].isin([0, 1]).all()

    def test_ratings_disabled_is_binary(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        assert feat["ratings_disabled"].isin([0, 1]).all()

    def test_no_nans_in_numeric_features(self):
        df = make_sample_df()
        feat, _ = build_features(df)
        for col in NUMERIC_FEATURES:
            assert feat[col].isnull().sum() == 0, \
                f"NaN found in numeric feature: {col}"


# â”€â”€ Tests: channel stats leakage guard â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestChannelStatsLeakage:

    def test_passing_train_stats_to_test(self):
        """Test set should use training channel stats, not its own."""
        df = make_sample_df(40)
        train_df = df.iloc[:30].copy()
        test_df  = df.iloc[30:].copy()

        _, train_stats = build_features(train_df)
        test_feat, _   = build_features(test_df, channel_stats=train_stats)

        # Should complete without error and have correct columns
        assert "channel_median_eng" in test_feat.columns

    def test_unseen_channel_gets_fallback(self):
        """A channel in test but not in train should get a non-NaN value."""
        train_df = make_sample_df(20)
        # Replace all channel names so test has a completely new one
        test_df = make_sample_df(5)
        test_df["channel_title"] = "BrandNewChannel"

        _, train_stats = build_features(train_df)
        test_feat, _   = build_features(test_df, channel_stats=train_stats)

        assert test_feat["channel_median_eng"].isnull().sum() == 0, \
            "Unseen channel should fall back to global median, not NaN"


# â”€â”€ Tests: edge cases â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestEdgeCases:

    def test_empty_tags_handled(self):
        df = make_sample_df(5)
        df["tags"] = ""        # all empty
        feat, _ = build_features(df)
        assert (feat["tag_count"] == 0).all()
        assert (feat["has_tags"] == 0).all()

    def test_empty_description_handled(self):
        df = make_sample_df(5)
        df["description"] = ""
        feat, _ = build_features(df)
        assert (feat["description_len"] == 0).all()

    def test_single_row(self):
        df = make_sample_df(1)
        feat, stats = build_features(df)
        assert len(feat) == 1
        assert len(stats) == 1

