# Socially — AI-Powered Social Media Creator Intelligence Platform

Socially is an AI-assisted creator intelligence dashboard built with Python and Streamlit. It helps creators explore public YouTube channel activity and estimate video engagement using a research model trained on historical India trending-video data. The current application includes public channel lookup, descriptive channel and video analytics, and a leakage-aware engagement prediction workflow. Content recommendations, trend forecasting, AI content generation, Instagram connectivity, user authentication, and database-backed storage are planned extensions that have not yet been validated.

## Setup

Use the existing Python 3.13 virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Put your YouTube Data API key in .env; never print or commit it.
```

Launch with the environment's Python so Windows does not resolve a different Streamlit installation:

```powershell
python -m streamlit run app.py
```

## Project layout

- `app.py`: Streamlit entry point and view orchestration.
- `pages/`: names and status metadata for the six dashboard views. The shared router keeps navigation styled consistently.
- `components/`: reusable sidebar, page header, metric cards, charts, and tables.
- `assets/`: Socially logo and dashboard stylesheet.
- `src/config.py`: project paths.
- `src/data_collection/`: YouTube API client, bounded collector, and connection check.
- `src/preprocessing/`: existing trending-video cleaning/features and new channel-snapshot preprocessing.
- `src/models/`: model training and inference, the chronological Research V2 engagement experiment, and descriptive account observations.
- `src/services/`: application-facing YouTube snapshot service.
- `src/utils/`: input validation and logging helpers.
- `data/raw/youtube/`: India trending dataset and temporary API snapshot CSVs. The large source CSV and API snapshots are intentionally excluded from Git; see `data/raw/youtube/README.md`.
- `data/processed/`: generated cleaned data, excluded from Git. API-derived channel summaries are not persisted here.
- `notebooks/`: six project notebooks from exploration through planned forecasting.
- `outputs/models/`: the selected Research V2 model and its configuration. Older/duplicate model artifacts and rollback backups are excluded from Git.
- `outputs/plots/` and `outputs/metrics/`: research figures and machine-readable evaluation results.
- `outputs/research_paper/Socially_Research_Paper_Draft.md`: research manuscript draft; update the author and repository details before submission.
- `tests/`: feature, model, and snapshot-analysis tests.
- `docs/`: architecture, methodology, API and UI notes.

Research V2 uses the 2017–2018 India trending-video dataset and predicts likes/views at each video's first observed trending snapshot. The chronological test result is documented in `docs/research_publication_audit.md` and the paper draft. It is not a validated predictor for ordinary uploads or current YouTube videos. V1 artifacts remain available in the local ignored backup folder and are not included in this repository.

## Commands

```powershell
python -m src.data_collection.check_youtube_api
python -m src.data_collection.youtube_collector '@mkbhd' '@GoogleDevelopers' '@TED' --limit 30
python -m pytest tests/test_research_v2.py tests/test_account_health.py tests/test_features.py -v
python -m streamlit run app.py
```

To reproduce Research V2 training, first download the `INvideos.csv` file and `IN_category_id.json` from the Kaggle dataset linked in `data/raw/youtube/README.md`, place them under `data/raw/youtube/`, then run:

```powershell
python -m src.models.research_v2 audit
python -m src.models.research_v2 train
```

The selected V2 model is committed so the engagement-prediction page can load without running training first. Raw datasets, generated cleaned CSVs, API snapshots, `.env`, and V1 backup artifacts are excluded by `.gitignore`.

The collector accepts handles or channel IDs and writes only to `data/raw/youtube/channels.csv` and `channel_videos.csv`. Keep initial collection small. Refresh or delete non-authorized API data within 30 days.

## Current functionality and limitations

The dashboard includes channel lookup, current public channel metrics, recent video data, an upload-sample chart, saved-model inference, and account observations. Content recommendations, trend forecasting, AI content generation, Instagram, authentication, and database-backed storage remain future work.

The Research V2 engagement model estimates likes/views at the first trending observation for historical India trending videos (2017–2018). It uses publication-time fields and buffered prior channel-title history, not title text, category, or current public channel snapshots. Its chronological test results do not establish performance for ordinary uploads or current videos. The older model-performance tests require legacy datasets/artifacts that are intentionally not included in this Git repository.

API values can be unavailable or hidden; these are preserved as missing rather than converted to zero. Public snapshots do not provide historical subscriber growth, watch time, impressions, or audience demographics.

YouTube policies limit retention of non-authorized API data and generally restrict derived metrics without the applicable analytics approval. For that reason, this prototype does not write a `channel_metrics.csv` containing derived channel scores. See [API documentation](docs/api_documentation.md) before deployment.

## Tests

Run the listed targeted test files after installing dependencies. The development environment used to prepare this repository did not have `pytest` available, so the full pytest runner was not executed here. Ten Research V2 test functions were invoked directly; see `docs/research_publication_audit.md` for the verification details.
