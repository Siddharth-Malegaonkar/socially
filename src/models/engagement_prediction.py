"""Safe inference adapter for the existing engagement model."""

from __future__ import annotations

import joblib
import pandas as pd
from joblib import parallel_backend
from src.config import MODELS_DIR

MODEL_PATH = MODELS_DIR / "rf_engagement.joblib"
RESEARCH_V2_MODEL_PATH = MODELS_DIR / "research_v2" / "selected_pipeline.joblib"


def load_model(path: Path = MODEL_PATH):
    """Load the unchanged saved Random Forest pipeline."""
    return joblib.load(path)


def make_prediction(model, values: dict) -> float:
    """Predict log10 engagement and return a 0-1 scale rate estimate."""
    frame = pd.DataFrame([values])
    expected = list(model.feature_names_in_)
    missing = sorted(set(expected) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing model input features: {', '.join(missing)}")
    # The saved forest was trained with n_jobs=-1. A single-thread inference
    # context is more portable in restricted environments and leaves the
    # persisted estimator unchanged.
    forest = model.named_steps.get("model") if hasattr(model, "named_steps") else None
    original_jobs = getattr(forest, "n_jobs", None)
    try:
        if forest is not None:
            forest.n_jobs = 1
        with parallel_backend("threading", n_jobs=1):
            log_rate = float(model.predict(frame[expected])[0])
    finally:
        if forest is not None:
            forest.n_jobs = original_jobs
    return float(10**log_rate)


def model_features(model) -> list[str]:
    """Expose the actual fitted feature names to drive a matching UI form."""
    return list(model.feature_names_in_)

