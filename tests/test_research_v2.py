"""Leakage regression tests for the Version 2 chronological experiment."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.research_v2 import FEATURES, TARGET, build_temporal_features, chronological_partitions, make_pipeline


def history_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"video_id": "past", "channel_title": "A", "publish_time": "2020-01-01T12:00:00Z", "trending_date": "2020-01-05", "likes": 10, "views": 100},
        {"video_id": "current", "channel_title": "A", "publish_time": "2020-02-10T12:00:00Z", "trending_date": "2020-02-20", "likes": 20, "views": 100},
        {"video_id": "future", "channel_title": "A", "publish_time": "2020-02-11T12:00:00Z", "trending_date": "2020-03-10", "likes": 90, "views": 100},
        {"video_id": "other", "channel_title": "B", "publish_time": "2020-02-10T12:00:00Z", "trending_date": "2020-02-20", "likes": 0, "views": 0},
    ])


def test_current_video_target_is_excluded_from_own_history():
    frame = history_fixture()
    # Deliberately place this row's observation before publication; its own ID
    # must still never contribute to its historical channel feature.
    frame.loc[frame.video_id == "current", "trending_date"] = "2020-01-01"
    features = build_temporal_features(frame).set_index("video_id")
    assert features.loc["current", "channel_video_count"] == 1
    assert features.loc["current", "channel_median_eng"] == pytest.approx(0.1)


def test_future_observation_target_changes_cannot_change_earlier_features():
    before = build_temporal_features(history_fixture()).set_index("video_id")
    changed = history_fixture()
    changed.loc[changed.video_id == "future", ["likes", "views"]] = [1, 1000]
    after = build_temporal_features(changed).set_index("video_id")
    assert before.loc["current", FEATURES].equals(after.loc["current", FEATURES])


def test_publication_precedes_target_observation_and_buffer_is_enforced():
    frame = history_fixture()
    # This older publication has an outcome observed too close to prediction time.
    frame.loc[frame.video_id == "past", "trending_date"] = "2020-02-09"
    features = build_temporal_features(frame).set_index("video_id")
    assert features.loc["current", "channel_video_count"] == 0
    assert pd.isna(features.loc["current", "channel_median_eng"])


def test_unseen_channel_has_explicit_missing_history():
    features = build_temporal_features(history_fixture()).set_index("video_id")
    assert features.loc["other", "channel_video_count"] == 0
    assert pd.isna(features.loc["other", "channel_median_eng"])


def test_zero_views_target_is_finite():
    features = build_temporal_features(history_fixture()).set_index("video_id")
    assert features.loc["other", TARGET] == -6
    assert np.isfinite(features[TARGET]).all()


def test_chronological_partitions_are_unique_and_ordered():
    data = []
    for day in range(1, 31):
        data.append({"video_id": f"v{day}", "channel_title": "A", "publish_time": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=day), "trending_date": pd.Timestamp("2020-03-01") + pd.Timedelta(days=day), "likes": day, "views": 100})
    frame = build_temporal_features(pd.DataFrame(data))
    train, validation, test, _ = chronological_partitions(frame)
    assert train.publish_time.max() < validation.publish_time.min()
    assert validation.publish_time.max() < test.publish_time.min()
    assert not (set(train.video_id) & set(validation.video_id))
    assert not (set(train.video_id) & set(test.video_id))
    assert not (set(validation.video_id) & set(test.video_id))


def test_duplicate_video_ids_are_rejected_before_feature_building():
    frame = pd.concat([history_fixture(), history_fixture().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="one first-trending observation"):
        build_temporal_features(frame)


def test_final_feature_schema_has_only_prediction_time_features():
    features = build_temporal_features(history_fixture())
    assert FEATURES == ["publish_hour", "publish_dayofweek", "publish_month", "channel_median_eng", "channel_video_count"]
    assert all(col in features for col in FEATURES)
    assert "days_to_trend" not in features
    assert "comments_disabled" not in features
    assert "ratings_disabled" not in features


def test_pipeline_imputer_is_fitted_on_training_data_only():
    model = make_pipeline("Ridge")
    train = pd.DataFrame({"publish_hour": [1, 2], "publish_dayofweek": [0, 1], "publish_month": [1, 2], "channel_median_eng": [0.1, np.nan], "channel_video_count": [1, 2]})
    model.fit(train[FEATURES], np.array([-1.0, -2.0]))
    assert model.named_steps["imputer"].statistics_[3] == pytest.approx(0.1)


def test_duplicate_ids_never_cross_chronological_partitions():
    data = []
    for day in range(1, 31):
        data.append({"video_id": f"unique{day}", "channel_title": "A", "publish_time": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=day), "trending_date": pd.Timestamp("2020-03-01") + pd.Timedelta(days=day), "likes": day, "views": 100})
    train, validation, test, metadata = chronological_partitions(build_temporal_features(pd.DataFrame(data)))
    assert metadata["duplicate_ids_across_partitions"] is False
    assert sum(map(len, [train, validation, test])) == 30
