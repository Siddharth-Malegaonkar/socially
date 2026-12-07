"""Leakage-aware chronological engagement experiment (Version 2).

The target is measured at each video's first trending observation. Channel
history features use only videos whose target observation date clears a
conservative two-calendar-day buffer before the current video's publication.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.preprocessing.video_preprocessing import load_clean, load_raw

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "outputs" / "models" / "research_v2"
PLOT_DIR = ROOT / "outputs" / "plots" / "research_v2"
METRIC_DIR = ROOT / "outputs" / "metrics"
FEATURES = [
    "publish_hour",
    "publish_dayofweek",
    "publish_month",
    "channel_median_eng",
    "channel_video_count",
]
TARGET = "log_engagement"
TARGET_RATIO = "engagement_rate"
OBSERVATION_BUFFER_DAYS = 2
SEED = 42

V1_METRICS = {
    "Median baseline": {"r2_log": -0.0060, "rmse_log": 0.6793, "mae_log": 0.4845},
    "Ridge": {"r2_log": 0.7834, "rmse_log": 0.3152, "mae_log": 0.2396},
    "Random Forest": {"r2_log": 0.8638, "rmse_log": 0.2500, "mae_log": 0.1631},
    "XGBoost": {"r2_log": 0.8611, "rmse_log": 0.2524, "mae_log": 0.1681},
}


def build_temporal_features(data: pd.DataFrame, observation_buffer_days: int = OBSERVATION_BUFFER_DAYS) -> pd.DataFrame:
    """Create features using only metadata and channel targets available at publication.

    `trending_date` is the dataset's day-level engagement observation date.
    Same-day and immediately preceding-day observations are excluded because
    neither an exact observation time nor its timezone is recorded.
    """
    if observation_buffer_days < 1:
        raise ValueError("Use at least a one-day buffer with date-only observations.")
    frame = data.copy().reset_index(drop=True)
    required = {"video_id", "channel_title", "publish_time", "trending_date", "likes", "views"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required source columns: {', '.join(sorted(missing))}")
    frame["publish_time"] = pd.to_datetime(frame["publish_time"], utc=True, errors="coerce")
    frame["trending_date"] = pd.to_datetime(frame["trending_date"], errors="coerce")
    frame["likes"] = pd.to_numeric(frame["likes"], errors="coerce")
    frame["views"] = pd.to_numeric(frame["views"], errors="coerce")
    frame = frame.dropna(subset=["publish_time", "trending_date", "likes", "views", "video_id", "channel_title"]).copy()
    if frame["video_id"].duplicated().any():
        raise ValueError("Expected one first-trending observation per video_id before feature construction.")

    frame[TARGET_RATIO] = frame["likes"] / frame["views"].clip(lower=1)
    frame[TARGET] = np.log10(frame[TARGET_RATIO].clip(lower=1e-6))
    frame["publication_day_utc"] = frame["publish_time"].dt.normalize().dt.tz_localize(None)
    frame["target_observation_day"] = frame["trending_date"].dt.normalize()
    frame["publish_hour"] = frame["publish_time"].dt.hour
    frame["publish_dayofweek"] = frame["publish_time"].dt.dayofweek
    frame["publish_month"] = frame["publish_time"].dt.month
    frame["channel_median_eng"] = np.nan
    frame["channel_video_count"] = 0

    for _, indices in frame.groupby("channel_title", sort=False).groups.items():
        channel_rows = frame.loc[list(indices)]
        for row_index, row in channel_rows.iterrows():
            # A full calendar-day buffer protects against date-only timestamps
            # and unknown collection timezone. The current row is excluded by ID.
            latest_allowed_observation = row["publication_day_utc"] - pd.Timedelta(days=observation_buffer_days)
            history = channel_rows.loc[
                (channel_rows.index != row_index)
                & (channel_rows["video_id"] != row["video_id"])
                & (channel_rows["publish_time"] < row["publish_time"])
                & (channel_rows["target_observation_day"] <= latest_allowed_observation)
            ]
            if not history.empty:
                frame.at[row_index, "channel_median_eng"] = history[TARGET_RATIO].median()
                frame.at[row_index, "channel_video_count"] = len(history)

    return frame.sort_values(["publish_time", "video_id"]).reset_index(drop=True)


def audit_dataset() -> dict:
    """Summarize raw, cleaned, and experiment-eligible records without saving data."""
    raw = load_raw()
    raw_rows = len(raw)
    removed_flag = raw["video_error_or_removed"].astype(str).str.upper().eq("TRUE")
    unremoved = raw.loc[~removed_flag].copy()
    exact_duplicate_rows = int(unremoved.duplicated().sum())
    exact_unique = unremoved.drop_duplicates()
    extra_video_observations = int(exact_unique.duplicated(subset=["video_id"], keep="first").sum())
    clean = load_clean(save=False)
    clean = clean.copy()
    invalid_publish = int(pd.to_datetime(clean["publish_time"], utc=True, errors="coerce").isna().sum())
    invalid_observation = int(pd.to_datetime(clean["trending_date"], errors="coerce").isna().sum())
    valid = clean.dropna(subset=["video_id", "channel_title", "publish_time", "trending_date", "views", "likes"]).copy()
    temporal = build_temporal_features(valid)
    categories = clean["category_name"].fillna("Unknown").value_counts().sort_values(ascending=False)
    target_ratio = temporal[TARGET_RATIO]
    target_log = temporal[TARGET]
    audit = {
        "source": "Kaggle Trending YouTube Video Statistics, India (INvideos.csv)",
        "raw": {"rows": raw_rows, "columns": len(raw.columns), "column_names": list(raw.columns)},
        "cleaned": {"rows": len(clean), "columns": len(clean.columns), "column_names": list(clean.columns)},
        "unique_video_ids_cleaned": int(clean["video_id"].nunique()),
        "unique_channels_cleaned": int(clean["channel_title"].nunique()),
        "row_reduction": {
            "removed_or_broken_rows": int(removed_flag.sum()),
            "exact_duplicate_rows_after_removed_filter": exact_duplicate_rows,
            "extra_daily_observations_removed_by_video_deduplication": extra_video_observations,
            "raw_minus_cleaned": raw_rows - len(clean),
        },
        "valid_experiment_records": len(temporal),
        "unusable_timestamp_rows_in_cleaned": {
            "invalid_publish_time": invalid_publish,
            "invalid_trending_observation_date": invalid_observation,
        },
        "date_ranges": {
            "publication_utc": [str(temporal["publish_time"].min()), str(temporal["publish_time"].max())],
            "trending_observation_day": [str(temporal["target_observation_day"].min().date()), str(temporal["target_observation_day"].max().date())],
        },
        "missing_values_raw": {str(k): int(v) for k, v in raw.isna().sum().items()},
        "missing_values_cleaned": {str(k): int(v) for k, v in clean.isna().sum().items()},
        "duplicate_video_ids_raw_extra_rows": int(raw.duplicated(subset=["video_id"], keep="first").sum()),
        "duplicate_video_ids_cleaned_extra_rows": int(clean.duplicated(subset=["video_id"], keep="first").sum()),
        "category_distribution": {str(k): int(v) for k, v in categories.items()},
        "target_ratio": {
            "count": int(target_ratio.count()),
            "min": float(target_ratio.min()),
            "median": float(target_ratio.median()),
            "mean": float(target_ratio.mean()),
            "max": float(target_ratio.max()),
            "zero_view_rows": int((temporal["views"] == 0).sum()),
        },
        "target_log10": {
            "count": int(target_log.count()),
            "min": float(target_log.min()),
            "median": float(target_log.median()),
            "mean": float(target_log.mean()),
            "max": float(target_log.max()),
            "std": float(target_log.std()),
        },
    }
    return audit


def chronological_partitions(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Create grouped 60/20/20 publication-time partitions with no shared timestamps."""
    ordered = frame.sort_values(["publish_time", "video_id"]).reset_index(drop=True)
    unique_times = ordered["publish_time"].drop_duplicates().sort_values().reset_index(drop=True)
    validation_start = unique_times.iloc[int(len(unique_times) * 0.60)]
    test_start = unique_times.iloc[int(len(unique_times) * 0.80)]
    train = ordered[ordered["publish_time"] < validation_start].copy()
    validation = ordered[(ordered["publish_time"] >= validation_start) & (ordered["publish_time"] < test_start)].copy()
    test = ordered[ordered["publish_time"] >= test_start].copy()
    ids = [set(x["video_id"]) for x in (train, validation, test)]
    if any(ids[i] & ids[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise AssertionError("Duplicate video IDs crossed a chronological partition.")
    if not (train["publish_time"].max() < validation["publish_time"].min() < test["publish_time"].min()):
        raise AssertionError("Publication timestamps are not strictly chronological across partitions.")
    config = {
        "strategy": "grouped chronological 60/20/20 by unique publish_time",
        "validation_start": validation_start.isoformat(),
        "test_start": test_start.isoformat(),
        "train_candidates": len(train),
        "validation": len(validation),
        "test": len(test),
        "train_video_ids": len(ids[0]),
        "validation_video_ids": len(ids[1]),
        "test_video_ids": len(ids[2]),
        "duplicate_ids_across_partitions": False,
    }
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True), config


def labels_available_before(rows: pd.DataFrame, prediction_start: pd.Timestamp, buffer_days: int = OBSERVATION_BUFFER_DAYS) -> pd.DataFrame:
    """Keep only labels observable with the conservative date buffer at a cutoff."""
    cutoff = pd.Timestamp(prediction_start).tz_convert("UTC").normalize().tz_localize(None) - pd.Timedelta(days=buffer_days)
    return rows.loc[rows["target_observation_day"] <= cutoff].copy()


def make_pipeline(model_name: str) -> Pipeline:
    """Build a training-only imputation/scaling pipeline and requested estimator."""
    estimators = {
        "Median baseline": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            n_jobs=1, random_state=SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            random_state=SEED, n_jobs=1, verbosity=0,
        ),
    }
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", estimators[model_name]),
    ])


def calculate_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Return comparable log-scale and inverse-transformed ratio metrics."""
    true_ratio = np.power(10.0, y_true_log)
    pred_ratio = np.power(10.0, y_pred_log)
    rmse_ratio = float(mean_squared_error(true_ratio, pred_ratio) ** 0.5)
    mae_ratio = float(mean_absolute_error(true_ratio, pred_ratio))
    return {
        "n": int(len(y_true_log)),
        "r2_log10": float(r2_score(y_true_log, y_pred_log)),
        "rmse_log10": float(mean_squared_error(y_true_log, y_pred_log) ** 0.5),
        "mae_log10": float(mean_absolute_error(y_true_log, y_pred_log)),
        "mse_log10": float(mean_squared_error(y_true_log, y_pred_log)),
        "r2_ratio": float(r2_score(true_ratio, pred_ratio)),
        "rmse_ratio": rmse_ratio,
        "mae_ratio": mae_ratio,
        "mse_ratio": float(mean_squared_error(true_ratio, pred_ratio)),
        "rmse_percentage_points": rmse_ratio * 100.0,
        "mae_percentage_points": mae_ratio * 100.0,
    }


def grouped_time_series_folds(frame: pd.DataFrame, n_splits: int = 5):
    """Yield expanding folds that never split identical publication timestamps."""
    unique_times = frame["publish_time"].drop_duplicates().sort_values().reset_index(drop=True)
    splitter = TimeSeriesSplit(n_splits=n_splits)
    for train_time_idx, validation_time_idx in splitter.split(unique_times):
        train_times = set(unique_times.iloc[train_time_idx])
        validation_times = set(unique_times.iloc[validation_time_idx])
        train_rows = frame[frame["publish_time"].isin(train_times)].copy()
        validation_rows = frame[frame["publish_time"].isin(validation_times)].copy()
        yield train_rows, validation_rows


def _fit_and_score(model_name: str, train_rows: pd.DataFrame, eval_rows: pd.DataFrame) -> tuple[Pipeline, dict, np.ndarray]:
    if train_rows.empty or eval_rows.empty:
        raise ValueError(f"Empty fit or evaluation partition for {model_name}.")
    model = make_pipeline(model_name)
    model.fit(train_rows[FEATURES], train_rows[TARGET])
    predictions = model.predict(eval_rows[FEATURES])
    return model, calculate_metrics(eval_rows[TARGET].to_numpy(), predictions), predictions


def _figure_save(fig, stem: str) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(PLOT_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _setup_figure():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    ax.set_facecolor("white")
    return fig, ax


def generate_figures(audit: dict, full_frame: pd.DataFrame, split_rows: dict, results: dict, cv_results: dict, selected_model: str, test_rows: pd.DataFrame, selected_pipeline: Pipeline, y_test_pred: np.ndarray) -> list[str]:
    """Write real-data research plots as 300-DPI PNG and vector PDF."""
    figures = []
    names = ["Raw snapshots", "Clean first-trending videos"]
    values = [audit["raw"]["rows"], audit["cleaned"]["rows"]]
    fig, ax = _setup_figure()
    ax.bar(names, values, color=["#94A3B8", "#C65D32"])
    ax.set_ylabel("Records")
    ax.set_title("Dataset reduction during preprocessing")
    for i, value in enumerate(values): ax.text(i, value, f"{value:,}", ha="center", va="bottom")
    fig.tight_layout(); _figure_save(fig, "01_dataset_reduction"); figures.append("01_dataset_reduction")

    fig, ax = _setup_figure()
    category = pd.Series(audit["category_distribution"]).sort_values()
    ax.barh(category.index, category.values, color="#334155")
    ax.set_xlabel("Videos")
    ax.set_title("Category distribution in cleaned dataset")
    fig.tight_layout(); _figure_save(fig, "02_category_distribution"); figures.append("02_category_distribution")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), facecolor="white")
    axes[0].hist(full_frame[TARGET_RATIO], bins=60, color="#C65D32", edgecolor="white")
    axes[0].set_xlabel("Likes / views ratio"); axes[0].set_ylabel("Videos"); axes[0].set_title("Observed ratio")
    axes[1].hist(full_frame[TARGET], bins=60, color="#334155", edgecolor="white")
    axes[1].set_xlabel("log10(likes / views)"); axes[1].set_ylabel("Videos"); axes[1].set_title("Model target")
    fig.tight_layout(); _figure_save(fig, "03_target_distribution"); figures.append("03_target_distribution")

    fig, ax = _setup_figure()
    for label, rows, color in (("Train candidates", split_rows["train"], "#334155"), ("Validation", split_rows["validation"], "#C65D32"), ("Test", split_rows["test"], "#16A34A")):
        date_counts = rows.groupby(rows["publish_time"].dt.date).size()
        ax.scatter(date_counts.index, [label] * len(date_counts), s=np.minimum(date_counts.values * 3, 60), color=color, alpha=.75, label=label)
    ax.set_xlabel("Publication date (UTC)"); ax.set_yticks([]); ax.set_title("Chronological publication-time partitions")
    ax.legend(frameon=False); fig.autofmt_xdate(); fig.tight_layout(); _figure_save(fig, "04_chronological_splits"); figures.append("04_chronological_splits")

    labels = list(results["final_test"].keys())
    for metric, title, stem in (("r2_log10", "R² on log10 target", "05_model_r2"), ("rmse_log10", "RMSE on log10 target", "06_model_rmse"), ("mae_log10", "MAE on log10 target", "07_model_mae")):
        fig, ax = _setup_figure()
        vals = [results["final_test"][name][metric] for name in labels]
        ax.bar(labels, vals, color=["#94A3B8", "#64748B", "#C65D32", "#334155"][:len(labels)])
        ax.set_ylabel(metric); ax.set_title(title); ax.tick_params(axis="x", rotation=15)
        fig.tight_layout(); _figure_save(fig, stem); figures.append(stem)

    actual = test_rows[TARGET].to_numpy()
    fig, ax = _setup_figure()
    ax.scatter(actual, y_test_pred, s=12, alpha=.35, color="#C65D32", edgecolors="none")
    lower = min(float(actual.min()), float(y_test_pred.min())); upper = max(float(actual.max()), float(y_test_pred.max()))
    ax.plot([lower, upper], [lower, upper], "--", color="#334155", linewidth=1)
    ax.set_xlabel("Observed log10(likes / views)"); ax.set_ylabel("Predicted log10(likes / views)")
    ax.set_title(f"Actual versus predicted — {selected_model} final test")
    fig.tight_layout(); _figure_save(fig, "08_actual_vs_predicted"); figures.append("08_actual_vs_predicted")

    residuals = actual - y_test_pred
    fig, ax = _setup_figure()
    ax.hist(residuals, bins=50, color="#C65D32", edgecolor="white")
    ax.axvline(0, color="#334155", linestyle="--")
    ax.set_xlabel("Observed - predicted log10 ratio"); ax.set_ylabel("Videos"); ax.set_title("Final test residual distribution")
    fig.tight_layout(); _figure_save(fig, "09_residual_distribution"); figures.append("09_residual_distribution")

    permutation = permutation_importance(
        selected_pipeline, test_rows[FEATURES], test_rows[TARGET],
        scoring="neg_root_mean_squared_error", n_repeats=10, random_state=SEED, n_jobs=1,
    )
    importance = pd.DataFrame({"feature": FEATURES, "mean": permutation.importances_mean, "std": permutation.importances_std}).sort_values("mean")
    fig, ax = _setup_figure()
    ax.barh(importance["feature"], importance["mean"], xerr=importance["std"], color="#334155", capsize=3)
    ax.set_xlabel("Increase in RMSE when permuted (log10 target)"); ax.set_title("Permutation feature importance — final test")
    fig.tight_layout(); _figure_save(fig, "10_permutation_importance"); figures.append("10_permutation_importance")

    fig, ax = _setup_figure()
    cv_names = list(cv_results)
    means = [cv_results[name]["rmse_log10_mean"] for name in cv_names]
    stds = [cv_results[name]["rmse_log10_std"] for name in cv_names]
    ax.bar(cv_names, means, yerr=stds, capsize=4, color=["#94A3B8", "#64748B", "#C65D32", "#334155"][:len(cv_names)])
    ax.set_ylabel("RMSE (log10 target)"); ax.set_title("Expanding-window chronological CV (mean ± SD)"); ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); _figure_save(fig, "11_chronological_cv_performance"); figures.append("11_chronological_cv_performance")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), facecolor="white")
    common = list(V1_METRICS)
    axes[0].bar(np.arange(len(common)) - .18, [V1_METRICS[n]["r2_log"] for n in common], width=.36, label="V1", color="#94A3B8")
    axes[0].bar(np.arange(len(common)) + .18, [results["final_test"][n]["r2_log10"] for n in common], width=.36, label="V2", color="#C65D32")
    axes[0].set_xticks(np.arange(len(common)), common, rotation=20); axes[0].set_title("R² (different test populations)"); axes[0].legend(frameon=False)
    axes[1].bar(np.arange(len(common)) - .18, [V1_METRICS[n]["rmse_log"] for n in common], width=.36, label="V1", color="#94A3B8")
    axes[1].bar(np.arange(len(common)) + .18, [results["final_test"][n]["rmse_log10"] for n in common], width=.36, label="V2", color="#C65D32")
    axes[1].set_xticks(np.arange(len(common)), common, rotation=20); axes[1].set_title("RMSE (log10 target; not directly comparable)")
    fig.suptitle("Version 1 versus Version 2 — evaluation protocols differ", fontsize=12)
    fig.tight_layout(); _figure_save(fig, "12_v1_v2_contextual_comparison"); figures.append("12_v1_v2_contextual_comparison")
    importance.to_csv(METRIC_DIR / "research_v2_permutation_importance.csv", index=False)
    return figures


def run_experiment() -> dict:
    """Run audit, chronological CV/validation/test, save V2 models and figures."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    clean = load_clean(save=False)
    audit = audit_dataset()
    temporal = build_temporal_features(clean)
    train_candidates, validation, test, partition_config = chronological_partitions(temporal)

    # Selection-stage training labels must have been observed before validation begins.
    train_fit = labels_available_before(train_candidates, validation["publish_time"].min())
    validation_start = validation["publish_time"].min()
    if train_fit.empty:
        raise ValueError("No training labels were observable before validation began.")

    model_names = ["Median baseline", "Ridge", "Random Forest", "XGBoost"]
    validation_models, validation_metrics, validation_predictions = {}, {}, {}
    for name in model_names:
        model, metrics, pred = _fit_and_score(name, train_fit, validation)
        validation_models[name] = model
        validation_metrics[name] = metrics
        validation_predictions[name] = pred
    selected_model = min((n for n in model_names if n != "Median baseline"), key=lambda n: validation_metrics[n]["rmse_log10"])

    # Expanding-window CV occurs only inside the 60% development partition.
    cv_values = {name: [] for name in model_names}
    cv_fold_rows = []
    for fold, (fold_train_candidates, fold_validation) in enumerate(grouped_time_series_folds(train_candidates, 5), start=1):
        fold_train = labels_available_before(fold_train_candidates, fold_validation["publish_time"].min())
        if fold_train.empty:
            raise ValueError(f"CV fold {fold} has no labels observable before its validation window.")
        for name in model_names:
            _, metrics, _ = _fit_and_score(name, fold_train, fold_validation)
            cv_values[name].append(metrics["rmse_log10"])
            cv_fold_rows.append({"fold": fold, "model": name, **metrics, "train_rows": len(fold_train), "validation_rows": len(fold_validation)})
    cv_summary = {
        name: {"rmse_log10_mean": float(np.mean(vals)), "rmse_log10_std": float(np.std(vals, ddof=1)), "fold_values": vals}
        for name, vals in cv_values.items()
    }

    test_start = test["publish_time"].min()
    final_candidates = pd.concat([train_candidates, validation], ignore_index=True)
    final_fit = labels_available_before(final_candidates, test_start)
    if final_fit["video_id"].duplicated().any():
        raise AssertionError("Duplicate training IDs exist after final fit eligibility filtering.")
    final_models, final_test_metrics, final_test_predictions = {}, {}, {}
    for name in model_names:
        model, metrics, pred = _fit_and_score(name, final_fit, test)
        final_models[name] = model
        final_test_metrics[name] = metrics
        final_test_predictions[name] = pred

    selected_pipeline = final_models[selected_model]
    selected_pred = final_test_predictions[selected_model]
    train_pred = selected_pipeline.predict(final_fit[FEATURES])
    train_metrics = calculate_metrics(final_fit[TARGET].to_numpy(), train_pred)
    validation_pred_selected = validation_predictions[selected_model]
    selected_validation_metrics = validation_metrics[selected_model]

    seen_channels = set(final_fit["channel_title"])
    seen_mask = test["channel_title"].isin(seen_channels).to_numpy()
    channel_subgroups = {
        "seen": calculate_metrics(test.loc[seen_mask, TARGET].to_numpy(), selected_pred[seen_mask]) if seen_mask.any() else None,
        "unseen": calculate_metrics(test.loc[~seen_mask, TARGET].to_numpy(), selected_pred[~seen_mask]) if (~seen_mask).any() else None,
    }
    dataset_split = {
        **partition_config,
        "selection_train_rows_with_observed_labels": len(train_fit),
        "selection_train_observation_cutoff": str(validation_start.tz_convert("UTC").date() - pd.Timedelta(days=OBSERVATION_BUFFER_DAYS)),
        "final_fit_candidates": len(final_candidates),
        "final_fit_rows_with_observed_labels": len(final_fit),
        "final_fit_observation_cutoff": str(test_start.tz_convert("UTC").date() - pd.Timedelta(days=OBSERVATION_BUFFER_DAYS)),
        "final_test_rows": len(test),
        "seen_channel_test_rows": int(seen_mask.sum()),
        "unseen_channel_test_rows": int((~seen_mask).sum()),
        "duplicate_ids_across_partitions": False,
    }
    audit["split"] = dataset_split
    audit["feature_availability"] = {
        "observation_date_column": "trending_date",
        "observation_precision": "day only; exact clock time and source timezone unavailable",
        "buffer": "only observations on or before publication UTC date minus two calendar days are eligible",
        "current_video_target_excluded": True,
        "features": FEATURES,
        "no_history_strategy": "channel_median_eng stays missing for training-fitted median imputation; channel_video_count=0",
    }

    results = {
        "experiment": "Socially Engagement Prediction Research V2",
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__, "joblib": joblib.__version__},
        "seed": SEED,
        "target": {"ratio": "likes / max(views, 1)", "log": "log10(max(ratio, 1e-6))", "interpretation": "observed likes-to-views ratio at first trending observation"},
        "features": FEATURES,
        "observation_buffer_days": OBSERVATION_BUFFER_DAYS,
        "hyperparameters": {
            "Median baseline": {"strategy": "median"},
            "Ridge": {"alpha": 1.0},
            "Random Forest": {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5, "random_state": SEED},
            "XGBoost": {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "random_state": SEED},
        },
        "dataset_audit": audit,
        "split": dataset_split,
        "validation": validation_metrics,
        "cross_validation": cv_summary,
        "final_test": final_test_metrics,
        "selected_model": selected_model,
        "selected_model_selection_rule": "lowest chronological validation RMSE on log10 target among Ridge, Random Forest, XGBoost; final test not used for selection",
        "selected_model_train_in_sample": train_metrics,
        "selected_model_validation": selected_validation_metrics,
        "selected_model_final_test": final_test_metrics[selected_model],
        "selected_model_test_seen_unseen_channels": channel_subgroups,
        "v1_reported_metrics": V1_METRICS,
        "v1_v2_comparison_note": "Not directly comparable: V1 used the original 80/20 split, 14 features (including leaked/unavailable fields), while V2 uses grouped chronological 60/20/20, observation-time label cutoffs, and five retained features.",
    }

    # Save isolated V2 artifacts; V1 files remain untouched.
    for name, model in final_models.items():
        safe = name.lower().replace(" ", "_")
        joblib.dump(model, MODEL_DIR / f"{safe}_pipeline.joblib")
    joblib.dump(selected_pipeline, MODEL_DIR / "selected_pipeline.joblib")
    (MODEL_DIR / "feature_schema.json").write_text(json.dumps({"features": FEATURES, "target": results["target"], "missing_history": audit["feature_availability"]["no_history_strategy"]}, indent=2), encoding="utf-8")
    (MODEL_DIR / "training_config.json").write_text(json.dumps({"seed": SEED, "buffer_days": OBSERVATION_BUFFER_DAYS, "split": dataset_split, "hyperparameters": results["hyperparameters"]}, indent=2), encoding="utf-8")

    rows = []
    for split_name, models in (("validation", validation_metrics), ("final_test", final_test_metrics)):
        for model_name, metrics in models.items(): rows.append({"split": split_name, "model": model_name, **metrics})
    for model_name, summary in cv_summary.items():
        rows.append({"split": "cv_mean", "model": model_name, "rmse_log10": summary["rmse_log10_mean"], "rmse_log10_std": summary["rmse_log10_std"], "n_folds": len(summary["fold_values"])})
    pd.DataFrame(rows).to_csv(METRIC_DIR / "research_v2_results.csv", index=False)
    pd.DataFrame(cv_fold_rows).to_csv(METRIC_DIR / "research_v2_cv_folds.csv", index=False)

    figures = generate_figures(
        audit, temporal,
        {"train": train_candidates, "validation": validation, "test": test},
        {"final_test": final_test_metrics}, cv_summary, selected_model, test, selected_pipeline, selected_pred,
    )
    results["figures"] = figures
    results["figure_formats"] = ["300-DPI PNG", "vector PDF"]
    (METRIC_DIR / "research_v2_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "train"), help="audit the data or run the full V2 experiment")
    args = parser.parse_args()
    if args.command == "audit":
        report = audit_dataset()
        (METRIC_DIR).mkdir(parents=True, exist_ok=True)
        (METRIC_DIR / "research_v2_dataset_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    result = run_experiment()
    print(f"Selected model: {result['selected_model']}")
    print(json.dumps(result["split"], indent=2))
    print(json.dumps(result["final_test"], indent=2))


if __name__ == "__main__":
    main()
