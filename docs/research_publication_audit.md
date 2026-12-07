# Socially Engagement Prediction: Research and Publication Audit

**Status:** Research V2 implemented and trained. This document reports the executed experiment, not a claim of production-grade or causal predictive validity.

## 1. Project structure and responsibilities

- `app.py`: Streamlit page routing and UI; the Engagement Prediction page consumes the V2 pipeline.
- `src/data_collection/`: YouTube API clients and collection routines.
- `src/preprocessing/video_preprocessing.py`: raw Kaggle CSV parsing, removal of broken rows, first-trending deduplication, and category lookup.
- `src/preprocessing/feature_engineering.py`: original V1 feature pipeline (preserved for traceability).
- `src/models/research_v2.py`: V2 temporal features, split and label-availability controls, model fitting/evaluation, and figure generation.
- `src/models/engagement_prediction.py`: persisted-model loading and inference adapter.
- `src/models/account_health.py`: account-health code, outside this engagement-model correction.
- `components/`: shared sidebar, header, charts, metric cards, and tables.
- `data/raw/youtube/`: original India trending dataset, category mapping, and channel files.
- `data/processed/videos_clean.csv`: preprocessed, one-row-per-video data.
- `outputs/models/research_v2/`: V2 model pipelines and feature/config metadata.
- `outputs/plots/research_v2/`: research figures in PNG and PDF.
- `outputs/metrics/`: machine-readable evaluation, CV folds, and feature importance.
- `outputs/backup/research_v1/`: preserved pre-correction model, plot, notebook, and source snapshots.
- `tests/`: existing checks plus V2 temporal-leakage regression cases.

## 2. Technology stack and versions

The training environment was Python 3.13.1, NumPy 2.2.0, pandas 2.2.3, scikit-learn 1.9.1, XGBoost 3.4.1, and joblib 1.6.0. The UI uses Streamlit. `requirements.txt` is the project's dependency manifest; some entries are ranges or unpinned, so it is not a complete lockfile.

## 3. Dataset, source, and license notes

The experiment reads `data/raw/youtube/INvideos.csv`, the India subset of the Kaggle Trending YouTube Video Statistics collection, and maps IDs with `IN_category_id.json`. This project copy has 37,352 raw rows and 16 columns. The cleaned first-trending dataset has 16,306 rows, 17 columns, 16,306 unique video IDs, and 1,421 channels. Publication UTC timestamps span 2017-05-27 20:27:30 through 2018-06-13 18:05:15. First-trending observation days span 2017-11-14 through 2018-06-14.

Raw description has 561 missing values; the cleaner fills those with empty strings. The cleaned category mapping has 69 missing category names, retained as `Unknown` for summaries. Raw data has 21,045 extra repeated video-ID rows. Cleaning excludes 11 rows marked removed/broken, removes 4,261 exact duplicate rows after this filter, and collapses repeated daily snapshots to the first trending observation (16,774 additional observations). Counts describe overlapping cleaning stages; raw-to-clean row reduction is 21,046.

The source distribution/license metadata was not embedded in the project files and has not been independently verified here. Confirm the Kaggle dataset's current terms and required attribution before external publication or redistribution. No additional collection was performed for this correction.

## 4. Cleaning and experiment eligibility

The existing cleaner parses `trending_date` from `%y.%d.%m`, parses `publish_time` as UTC, converts boolean flags, fills descriptions, normalizes `[none]` tags, drops removed/broken records, removes exact duplicates, sorts by trending day, keeps one earliest trending snapshot per `video_id`, and joins category names. All 16,306 cleaned records have usable publication and observation dates and numeric views/likes in the executed experiment.

## 5. Feature engineering and prediction-time availability

The V2 outcome is `engagement_rate = likes / max(views, 1)`, with modeled target `log_engagement = log10(max(engagement_rate, 1e-6))`. Its dataset median ratio is 0.008247 (0.825%); mean is 0.021714; range is 0 to 0.381917. The log target has mean -2.0739 and standard deviation 0.8090. No cleaned row has zero views.

| Retained feature | Definition | Availability |
|---|---|---|
| `publish_hour` | UTC hour from `publish_time` | At scheduling/publication |
| `publish_dayofweek` | UTC weekday, Monday=0 | At scheduling/publication |
| `publish_month` | UTC month | At scheduling/publication |
| `channel_median_eng` | Median prior same-channel likes/views with earlier publication and eligible observed outcome | Missing if no eligible history; imputed inside training pipeline |
| `channel_video_count` | Count of those prior eligible same-channel records | Zero if no eligible history |

The two history features exclude the current video and require `trending_date` no later than publication UTC date minus two calendar days. `trending_date` has only day resolution and no known collection timezone; this conservative gap avoids treating same-day/recent observations as known. The imputer and scaler are fitted separately within each training fold. The target floor affects zero/very small engagement rates.

The V1 schema had 14 fields. V2 excludes target-derived or post-publication fields (`days_to_trend`, views/likes and other outcome values), response flags (`comments_disabled`, `ratings_disabled`), and text/category fields not supported by a validated prediction-time pipeline. It replaces whole-dataset channel aggregates with strictly prior, buffered history. Only the five fields above are used in the fitted V2 model.

## 6. Engagement model training and selection

Four estimators were compared: median `DummyRegressor`; Ridge (`alpha=1`); Random Forest (`n_estimators=300`, `max_depth=12`, `min_samples_leaf=5`, seed 42); XGBoost (`n_estimators=500`, `max_depth=6`, learning rate 0.05, subsample 0.8, column sample 0.8, minimum child weight 5, seed 42). Model inputs pass through a median imputer and `StandardScaler` fitted only on the fit data. No test-set `eval_set` is passed to XGBoost.

Rows are ordered and split at unique publication timestamps into grouped chronological 60/20/20 train-candidate, validation, and test windows. Boundaries are 2018-03-05 13:30:44 UTC (validation starts) and 2018-04-24 10:29:33 UTC (test starts). Candidate sizes are 9,783 / 3,258 / 3,265 video IDs, with no shared IDs or publication timestamps across partitions. Because outcomes may be observed after publication, model-fit labels must also be available by each evaluation window's start minus the two-day buffer: 9,579 usable selection-training rows (cutoff 2018-03-03) and 12,881 final-fit rows (cutoff 2018-04-22). The final test is evaluated once after choosing among learned models on validation RMSE; selected model is Random Forest.

Five expanding-window time-series folds were evaluated within the training-candidate period, respecting grouped publication timestamps and label cutoffs. Mean log-target RMSE ± sample standard deviation: median baseline 0.8422 ± 0.0385; Ridge 0.7366 ± 0.0583; Random Forest 0.5025 ± 0.0436; XGBoost 0.5379 ± 0.0461.

### Validation results (n=3,258)

| Model | R² log10 | RMSE log10 | MAE log10 | RMSE ratio (percentage points) | MAE ratio (percentage points) |
|---|---:|---:|---:|---:|---:|
| Median baseline | -0.0010 | 0.8251 | 0.5182 | 3.289 | 1.738 |
| Ridge | 0.2479 | 0.7153 | 0.4260 | 23.483 | 2.520 |
| Random Forest | 0.4303 | 0.6225 | 0.2827 | 1.513 | 0.743 |
| XGBoost | 0.2956 | 0.6922 | 0.3212 | 1.816 | 0.861 |

### Final chronological test results (n=3,265)

| Model | R² log10 | RMSE log10 | MAE log10 | R² ratio | RMSE ratio (percentage points) | MAE ratio (percentage points) |
|---|---:|---:|---:|---:|---:|---:|
| Median baseline | -0.0550 | 0.6951 | 0.4915 | -0.2939 | 3.583 | 2.018 |
| Ridge | 0.3653 | 0.5392 | 0.3362 | -8.3490 | 9.630 | 2.127 |
| Random Forest | 0.5803 | 0.4385 | 0.2098 | 0.7068 | 1.705 | 0.836 |
| XGBoost | 0.5482 | 0.4549 | 0.2353 | 0.6666 | 1.819 | 0.888 |

Ratio-scale RMSE for Ridge is particularly poor because exponentiating log predictions creates large errors on the heavy-tailed ratio scale; log-scale and ratio-scale metrics answer different questions. Random Forest selected on validation has final test log-RMSE 0.4385 and ratio MAE 0.00836 (0.836 percentage points). It scores on 2,839 test rows from channels seen in final fit (log-RMSE 0.4275; ratio MAE 0.758 percentage points) and 426 unseen-channel rows (0.5056; 1.351 percentage points). This gap limits claims for newly encountered channels.

Reported V1 results were median baseline R²=-0.0060/RMSE=0.6793/MAE=0.4845; Ridge 0.7834/0.3152/0.2396; Random Forest 0.8638/0.2500/0.1631; XGBoost 0.8611/0.2524/0.1681. V1 used a random 80/20 split and 14 fields including leakage/unavailable fields. Those test results are not directly comparable to V2's chronological, availability-filtered test population. V1 artifacts were copied to `outputs/backup/research_v1/`; original artifacts remain in place.

## 7. Other model areas

Account Health, recommendation, trend-forecasting, and AI generation algorithms were not changed by the V2 correction. Their methodology has not been revalidated as part of this experiment. Do not interpret their screens or outputs as validated by the engagement results above.

## 8. Application and API flow

The app is a Streamlit multi-page prototype. Its live public channel path passes an identifier to `src/services/youtube_service.py`, which calls the YouTube API integration under `src/data_collection/`, then formats returned public channel/video data for the Overview/Account Health screens. Engagement prediction loads `outputs/models/research_v2/selected_pipeline.joblib` and accepts planned time plus optional prior channel-history summaries; it does not fetch account-private analytics. API keys belong in `.env` and must not be committed. No credential values are recorded here.

## 9. Storage and database

The current application persists datasets and model artifacts as CSV/JSON/joblib files in the project tree. `database/` is future/planned; no production relational schema or durable user database is part of this implementation. Live fetched channel snapshots are held in Streamlit's in-process cache, not represented as a durable account data store.

## 10. Tests and verification

Ten V2 leakage/partition cases were directly executed successfully: current-row exclusion, future-target invariance, buffer enforcement, missing history, zero-view floor, chronological order, duplicate rejection, feature schema, training-only imputer, and duplicate-ID partition metadata. The actual `pytest` executable is not installed in `.venv`; installing it failed because the configured package index returned no pytest candidates. Therefore these direct calls are not represented as a full pytest run, and the existing suite has not been fully run in pytest.

`compileall` passed for the app and changed model modules. The saved model loaded and returned a finite result for a no-history input. Streamlit `AppTest` rendered Overview, Engagement Prediction, Account Health, Content Recommendations, Trend Forecasting, and AI Content Studio with zero app exceptions each. No YouTube collection or live API test was run for this correction.

## 11. Security and privacy

The project uses an environment-based API key convention. Keep `.env` untracked, rotate any credential accidentally committed or shared, and avoid persisting API responses beyond platform and project retention rules. Current prototype authentication and user authorization are not implemented; connected-account navigation is not proof of authenticated ownership.

## 12. Figures and reproducibility

Twelve figures were generated from the executed data and fitted model under `outputs/plots/research_v2/`, each as 300-DPI PNG and vector PDF: dataset reduction, category distribution, target distributions, chronological split, model R²/RMSE/MAE, actual-vs-predicted, residuals, permutation importance, expanding CV, and V1/V2 protocol context. Metrics and CV folds are stored under `outputs/metrics/`.

Reproduce from the project root with:

```powershell
.venv\Scripts\python.exe -m src.models.research_v2 audit
.venv\Scripts\python.exe -m src.models.research_v2 train
.venv\Scripts\python.exe -m compileall -q app.py src/models/research_v2.py src/models/engagement_prediction.py
```

Install the declared development dependency `pytest` in the existing environment when the configured package index provides it, then run `.venv\Scripts\python.exe -m pytest`. The complete model training and figure generation take about a minute on the observed workstation.

## 13. Limitations and implementation status

This is observational prediction, not causal evidence that changing publish time improves engagement. The outcome exists only for videos selected into the 2017–2018 India trending collection, measured at each video's first recorded trending snapshot; it is neither a fixed post-publication horizon nor representative of ordinary uploads or today's platforms. Selection into trending and variable time-to-first-trending create selection and measurement bias. Day-resolution observations require conservative but not provably exact availability assumptions. The available channel-history summary is sparse for newer/unseen creators. Temporal seasonality, platform changes, and drift since 2018 are untested. No calibrated prediction interval or uncertainty estimate is provided. Ratio RMSE is sensitive to outliers; log and ratio metrics must be read together.

**Completed:** V1 backup; dataset/feature availability audit; leakage-aware V2 features; grouped chronological split and label cutoffs; baseline/Ridge/Random Forest/XGBoost validation, chronological CV and final evaluation; V2 artifacts, metrics, figures; prediction-screen integration; direct leakage tests and Streamlit render check.

**Partial:** full pytest suite could not run because pytest was unavailable from the configured package index; provenance/license verification was not embedded in the repository; other ML modules remain unvalidated.

**Planned:** rerun full pytest when the dependency is available; validate against a modern, fixed-horizon dataset with publication-time covariates and timestamped observation snapshots; add uncertainty calibration and monitored temporal drift before treating this as decision support.
