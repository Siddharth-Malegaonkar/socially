"""
test_model_performance.py
--------------------------
Integration tests â€” load the saved models and assert they hit minimum
quality bars on the test split of the real dataset.

These tests verify the model hasn't regressed after any code change.
Run with:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.video_preprocessing import load_clean
from src.preprocessing.feature_engineering import build_features, ALL_FEATURES, TARGET
from sklearn.metrics import r2_score, mean_squared_error

MODELS_DIR = Path(__file__).resolve().parents[1] / "outputs" / "models"


# â”€â”€ Fixtures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@pytest.fixture(scope="module")
def test_split():
    """Load data and return the test split (same split used in training)."""
    df = load_clean(save=False)
    df = df.sort_values("publish_time").reset_index(drop=True)
    split_idx = int(len(df) * 0.80)

    train_raw = df.iloc[:split_idx].copy()
    test_raw  = df.iloc[split_idx:].copy()

    _, channel_stats = build_features(train_raw, channel_stats=None)
    test_feat, _     = build_features(test_raw, channel_stats=channel_stats)
    test_feat = test_feat.dropna(subset=ALL_FEATURES + [TARGET])

    return test_feat[ALL_FEATURES], test_feat[TARGET].values


@pytest.fixture(scope="module")
def train_split():
    """Return training split for cross-validation checks."""
    df = load_clean(save=False)
    df = df.sort_values("publish_time").reset_index(drop=True)
    split_idx = int(len(df) * 0.80)

    train_raw = df.iloc[:split_idx].copy()
    train_feat, _ = build_features(train_raw, channel_stats=None)
    train_feat = train_feat.dropna(subset=ALL_FEATURES + [TARGET])

    return train_feat[ALL_FEATURES], train_feat[TARGET].values


# â”€â”€ Model loading tests â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestModelFiles:

    def test_ridge_model_exists(self):
        assert (MODELS_DIR / "ridge_engagement.joblib").exists(), \
            "Ridge model file not found â€” run train.py first"

    def test_rf_model_exists(self):
        assert (MODELS_DIR / "rf_engagement.joblib").exists(), \
            "Random Forest model file not found â€” run train.py first"

    def test_xgb_model_exists(self):
        assert (MODELS_DIR / "xgb_engagement.joblib").exists(), \
            "XGBoost model file not found â€” run train.py first"

    def test_channel_stats_exists(self):
        assert (MODELS_DIR / "channel_stats.joblib").exists(), \
            "Channel stats file not found â€” run train.py first"


# â”€â”€ Performance regression tests â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# These thresholds are set below what we actually achieved, so the test
# catches genuine regressions without being brittle to small fluctuations.

class TestModelPerformance:

    # Minimum RÂ² thresholds (set 5 points below achieved values)
    RIDGE_MIN_R2 = 0.73    # achieved 0.782
    RF_MIN_R2    = 0.83    # achieved 0.860
    XGB_MIN_R2   = 0.83    # achieved 0.857

    # Maximum RMSE thresholds
    RIDGE_MAX_RMSE = 0.37  # achieved 0.316
    RF_MAX_RMSE    = 0.30  # achieved 0.253
    XGB_MAX_RMSE   = 0.30  # achieved 0.257

    def test_ridge_r2_above_threshold(self, test_split):
        X_test, y_test = test_split
        model = joblib.load(MODELS_DIR / "ridge_engagement.joblib")
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        assert r2 >= self.RIDGE_MIN_R2, \
            f"Ridge RÂ²={r2:.4f} below minimum {self.RIDGE_MIN_R2}"

    def test_ridge_rmse_below_threshold(self, test_split):
        X_test, y_test = test_split
        model = joblib.load(MODELS_DIR / "ridge_engagement.joblib")
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        assert rmse <= self.RIDGE_MAX_RMSE, \
            f"Ridge RMSE={rmse:.4f} above maximum {self.RIDGE_MAX_RMSE}"

    def test_rf_r2_above_threshold(self, test_split):
        X_test, y_test = test_split
        model = joblib.load(MODELS_DIR / "rf_engagement.joblib")
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        assert r2 >= self.RF_MIN_R2, \
            f"Random Forest RÂ²={r2:.4f} below minimum {self.RF_MIN_R2}"

    def test_rf_rmse_below_threshold(self, test_split):
        X_test, y_test = test_split
        model = joblib.load(MODELS_DIR / "rf_engagement.joblib")
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        assert rmse <= self.RF_MAX_RMSE, \
            f"Random Forest RMSE={rmse:.4f} above maximum {self.RF_MAX_RMSE}"

    def test_xgb_r2_above_threshold(self, test_split):
        X_test, y_test = test_split
        prep, xgb_model = joblib.load(MODELS_DIR / "xgb_engagement.joblib")
        X_transformed = prep.transform(X_test)
        y_pred = xgb_model.predict(X_transformed)
        r2 = r2_score(y_test, y_pred)
        assert r2 >= self.XGB_MIN_R2, \
            f"XGBoost RÂ²={r2:.4f} below minimum {self.XGB_MIN_R2}"

    def test_xgb_rmse_below_threshold(self, test_split):
        X_test, y_test = test_split
        prep, xgb_model = joblib.load(MODELS_DIR / "xgb_engagement.joblib")
        X_transformed = prep.transform(X_test)
        y_pred = xgb_model.predict(X_transformed)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        assert rmse <= self.XGB_MAX_RMSE, \
            f"XGBoost RMSE={rmse:.4f} above maximum {self.XGB_MAX_RMSE}"

    def test_rf_beats_baseline(self, test_split):
        """Random Forest must beat the naive median predictor."""
        X_test, y_test = test_split
        model = joblib.load(MODELS_DIR / "rf_engagement.joblib")

        baseline_pred = np.full(len(y_test), np.median(y_test))
        baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

        y_pred = model.predict(X_test)
        model_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        assert model_rmse < baseline_rmse, \
            f"RF RMSE ({model_rmse:.4f}) should beat baseline ({baseline_rmse:.4f})"

    def test_predictions_in_valid_range(self, test_split):
        """Predicted engagement rates should be physically plausible (0 to 100%)."""
        X_test, y_test = test_split
        model = joblib.load(MODELS_DIR / "rf_engagement.joblib")
        y_pred_log = model.predict(X_test)
        y_pred_rate = 10 ** y_pred_log

        assert (y_pred_rate >= 0).all(), "Negative engagement rate predicted"
        assert (y_pred_rate <= 2.0).all(), \
            "Engagement rate > 200% predicted â€” something is wrong"


# â”€â”€ Cross-validation sanity check â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestCrossValidation:

    def test_rf_cv_r2_above_threshold(self, train_split):
        """5-fold time-series CV on training data â€” RÂ² should be consistently positive."""
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.pipeline import Pipeline

        X_train, y_train = train_split
        NUMERIC_FEATURES = [c for c in X_train.columns if c != "category_name"]
        CATEGORICAL_FEATURES = ["category_name"]

        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
        ])
        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=100, max_depth=10, min_samples_leaf=5,
                n_jobs=-1, random_state=42,
            )),
        ])

        tscv = TimeSeriesSplit(n_splits=5)
        r2_scores = []
        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            pipe.fit(X_tr, y_tr)
            r2_scores.append(r2_score(y_val, pipe.predict(X_val)))

        mean_r2 = np.mean(r2_scores)
        assert mean_r2 > 0.60, \
            f"Mean CV RÂ²={mean_r2:.4f} is too low â€” possible overfitting or data issue"

