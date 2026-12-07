"""
train.py
--------
Predict YouTube video ENGAGEMENT RATE (likes / views) â€” the metric that
tells creators how compelling their content is, independent of reach.

Target:  log10(engagement_rate + 1e-6)
         Back-transform: 10^pred  gives predicted engagement rate (0â€“1 scale)

Models:
  Baseline  â€“ global median predictor
  Ridge     â€“ linear, interpretable
  Random Forest â€“ captures non-linearities, gives feature importance
  XGBoost   â€“ gradient boosting, typically best on tabular data

Split: time-ordered 80/20 on publish_time (train on past, test on future)

Key anti-leakage measure:
  Channel historical stats (median engagement, video count) are computed
  from the TRAINING set only, then applied to both train and test.

Outputs:
  outputs/models/ridge_engagement.joblib
  outputs/models/rf_engagement.joblib
  outputs/models/xgb_engagement.joblib
  outputs/plots/engagement_feature_importance.png
  outputs/plots/engagement_actual_vs_predicted.png
  outputs/plots/engagement_rate_distribution.png
"""

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# â”€â”€ Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "outputs" / "models"
PLOTS_DIR  = ROOT / "outputs" / "plots"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

from src.preprocessing.feature_engineering import (
    ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES,
    TARGET, TARGET_LABEL, build_features,
)
from src.preprocessing.video_preprocessing import load_clean


# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    # Convert log-scale RMSE back to engagement-rate units for intuition
    # median predicted engagement rate
    med_eng = float(np.median(10 ** y_pred))

    print(f"  [{label:<18}]  RMSE={rmse:.4f}  MAE={mae:.4f}  RÂ²={r2:.4f}  "
          f"median_pred_eng={med_eng:.4f}")
    return {"model": label, "rmse": rmse, "mae": mae, "r2": r2}


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


# â”€â”€ Plots â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def plot_distribution(y_true: np.ndarray, path: Path):
    """Distribution of actual engagement rates in test set."""
    eng_rates = 10 ** y_true
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(eng_rates, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Engagement Rate (likes / views)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution of Engagement Rate â€” Test Set")

    axes[1].hist(y_true, bins=60, color="coral", edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("logâ‚â‚€(Engagement Rate)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Distribution of logâ‚â‚€(Engagement Rate) â€” Test Set")

    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved â†’ {path}")


def plot_feature_importance(rf_pipeline: Pipeline, feature_names: list, path: Path):
    rf = rf_pipeline.named_steps["model"]
    importances = rf.feature_importances_
    top_n = min(20, len(feature_names))
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [feature_names[i] for i in indices[::-1]],
        importances[indices[::-1]],
        color="steelblue",
    )
    ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)")
    ax.set_title("Random Forest â€” Feature Importances for Engagement Rate")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved â†’ {path}")


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    preds: dict,          # {label: y_pred array}
    path: Path,
):
    n = len(preds)
    colors = ["coral", "steelblue", "seagreen", "mediumpurple"]
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (label, y_pred), color in zip(axes, preds.items(), colors):
        ax.scatter(y_true, y_pred, alpha=0.25, s=7, color=color)
        lims = [
            min(y_true.min(), y_pred.min()),
            max(y_true.max(), y_pred.max()),
        ]
        ax.plot(lims, lims, "k--", linewidth=1, label="Perfect fit")
        ax.set_xlabel("Actual logâ‚â‚€(engagement rate)")
        ax.set_ylabel("Predicted logâ‚â‚€(engagement rate)")
        ax.set_title(label)
        ax.legend()

    plt.suptitle("Actual vs Predicted Engagement Rate â€” Test Set", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved â†’ {path}")


# â”€â”€ Main â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def train():
    print("=" * 65)
    print("Socially â€” YouTube Engagement Rate Prediction")
    print("=" * 65)

    # 1. Load data
    print("\n[1/6] Loading and cleaning data...")
    df_clean = load_clean(save=True)
    print(f"      {len(df_clean):,} unique videos after deduplication")

    # 2. Time-ordered split FIRST (before feature engineering) to avoid leakage
    print("\n[2/6] Time-ordered train/test split (80/20)...")
    df_clean = df_clean.sort_values("publish_time").reset_index(drop=True)
    split_idx = int(len(df_clean) * 0.80)
    train_raw = df_clean.iloc[:split_idx].copy()
    test_raw  = df_clean.iloc[split_idx:].copy()

    # 3. Feature engineering â€” channel stats from TRAIN only
    print("\n[3/6] Engineering features (channel stats from train split only)...")
    train_feat, channel_stats = build_features(train_raw, channel_stats=None)
    test_feat,  _             = build_features(test_raw,  channel_stats=channel_stats)

    # Drop rows with NaN in required columns
    required = ALL_FEATURES + [TARGET]
    train_feat = train_feat.dropna(subset=required)
    test_feat  = test_feat.dropna(subset=required)

    X_train = train_feat[ALL_FEATURES]
    y_train = train_feat[TARGET].values
    X_test  = test_feat[ALL_FEATURES]
    y_test  = test_feat[TARGET].values

    print(f"      Train: {len(train_feat):,} rows  |  Test: {len(test_feat):,} rows")
    print(f"      Train period: {train_raw['publish_time'].min().date()} "
          f"â†’ {train_raw['publish_time'].max().date()}")
    print(f"      Test period:  {test_raw['publish_time'].min().date()} "
          f"â†’ {test_raw['publish_time'].max().date()}")

    # Engagement rate stats
    train_eng = 10 ** y_train
    print(f"\n      Engagement rate in train set:")
    print(f"        mean={train_eng.mean():.4f}  median={np.median(train_eng):.4f}  "
          f"max={train_eng.max():.4f}")

    # 4. Train models
    print("\n[4/6] Training models...")

    # Baseline
    baseline_val = np.median(y_train)
    baseline_pred = np.full_like(y_test, fill_value=baseline_val)
    print("  Baseline (median):")
    compute_metrics(y_test, baseline_pred, "Baseline")

    # Ridge
    ridge_pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", Ridge(alpha=1.0)),
    ])
    ridge_pipe.fit(X_train, y_train)
    y_pred_ridge = ridge_pipe.predict(X_test)
    print("  Ridge Regression:")
    ridge_res = compute_metrics(y_test, y_pred_ridge, "Ridge")

    # Random Forest
    rf_pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            n_jobs=-1, random_state=42,
        )),
    ])
    rf_pipe.fit(X_train, y_train)
    y_pred_rf = rf_pipe.predict(X_test)
    print("  Random Forest:")
    rf_res = compute_metrics(y_test, y_pred_rf, "Random Forest")

    # XGBoost
    # Build preprocessor separately so XGBoost gets a dense array
    prep = make_preprocessor()
    X_train_xgb = prep.fit_transform(X_train)
    X_test_xgb  = prep.transform(X_test)

    xgb_model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_model.fit(
        X_train_xgb, y_train,
        eval_set=[(X_test_xgb, y_test)],
        verbose=False,
    )
    y_pred_xgb = xgb_model.predict(X_test_xgb)
    print("  XGBoost:")
    xgb_res = compute_metrics(y_test, y_pred_xgb, "XGBoost")

    # 5. Save models
    joblib.dump(ridge_pipe, MODELS_DIR / "ridge_engagement.joblib")
    joblib.dump(rf_pipe,    MODELS_DIR / "rf_engagement.joblib")
    joblib.dump((prep, xgb_model), MODELS_DIR / "xgb_engagement.joblib")
    joblib.dump(channel_stats, MODELS_DIR / "channel_stats.joblib")
    print(f"\n  Models saved â†’ {MODELS_DIR}")

    # 6. Plots
    print("\n[5/6] Generating plots...")

    plot_distribution(y_test, PLOTS_DIR / "engagement_rate_distribution.png")

    ohe = rf_pipe.named_steps["prep"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    all_names = NUMERIC_FEATURES + cat_names

    plot_feature_importance(
        rf_pipe, all_names,
        PLOTS_DIR / "engagement_feature_importance.png"
    )
    plot_actual_vs_predicted(
        y_test,
        {
            "Ridge":         y_pred_ridge,
            "Random Forest": y_pred_rf,
            "XGBoost":       y_pred_xgb,
        },
        PLOTS_DIR / "engagement_actual_vs_predicted.png",
    )

    # 7. Summary
    print("\n" + "=" * 65)
    print("RESULTS SUMMARY  (target = logâ‚â‚€(engagement rate))")
    print("=" * 65)
    summary = pd.DataFrame([
        {"Model": "Baseline (median)",
         "RMSE": round(np.sqrt(mean_squared_error(y_test, baseline_pred)), 4),
         "MAE":  round(mean_absolute_error(y_test, baseline_pred), 4),
         "RÂ²":   round(r2_score(y_test, baseline_pred), 4)},
        {"Model": "Ridge Regression",
         "RMSE": round(ridge_res["rmse"], 4),
         "MAE":  round(ridge_res["mae"], 4),
         "RÂ²":   round(ridge_res["r2"], 4)},
        {"Model": "Random Forest",
         "RMSE": round(rf_res["rmse"], 4),
         "MAE":  round(rf_res["mae"], 4),
         "RÂ²":   round(rf_res["r2"], 4)},
        {"Model": "XGBoost",
         "RMSE": round(xgb_res["rmse"], 4),
         "MAE":  round(xgb_res["mae"], 4),
         "RÂ²":   round(xgb_res["r2"], 4)},
    ])
    print(summary.to_string(index=False))
    print()
    print("What the metrics mean:")
    print("  RMSE / MAE  â€” error on logâ‚â‚€(engagement_rate) scale")
    print("  RMSE 0.20   â†’ predictions are within 10^0.20 â‰ˆ 1.6Ã— of actual rate")
    print("  RÂ²          â€” fraction of engagement-rate variance explained")
    print()
    print("[6/6] Done.")


if __name__ == "__main__":
    train()

