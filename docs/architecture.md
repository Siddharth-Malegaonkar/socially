# Architecture

The Streamlit entry point (`app.py`) uses reusable presentation elements under `components/`. Sidebar metadata lives under `pages/`, while each view is routed centrally to keep a consistent navigation shell. `src/services/youtube_service.py` coordinates API calls, `src/data_collection/` handles YouTube access and ingestion, and `src/preprocessing/` cleans the original trending dataset and new public channel snapshots.

The existing model training pipeline remains in `src/models/train.py`. Inference loads the unchanged `outputs/models/rf_engagement.joblib` through `src/models/engagement_prediction.py`. Descriptive health observations are exposed through `src/models/account_health.py` and implemented in channel preprocessing. `src/config.py` centralizes project paths.

## Data flow

`YouTube Data API → YouTube service → in-memory Streamlit view or bounded raw snapshot CSV → snapshot preprocessing → transient descriptive UI`

The historical India trending dataset has its own cleaning and feature pipeline. API snapshot summaries are not saved as persistent derived metrics. Never run the training script without first choosing a separate output path and an approved model update plan; the current training script writes files into the saved model directory.
