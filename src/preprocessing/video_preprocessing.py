"""
load.py
-------
Load, clean, and deduplicate the YouTube India trending dataset.

Key decisions:
- Parse trending_date from YY.DD.MM format
- Deduplicate to ONE row per video_id (first trending snapshot)
  → eliminates target leakage from daily re-scrapes
- Merge human-readable category names from IN_category_id.json
- Drop broken/removed videos (video_error_or_removed == True)
"""

import json
from pathlib import Path
import pandas as pd
from src.config import PROCESSED_DIR, RAW_YOUTUBE_DIR

# ── Paths ────────────────────────────────────────────────────────────────────
RAW_DIR = RAW_YOUTUBE_DIR
VIDEOS_CSV = RAW_DIR / "INvideos.csv"
CATEGORIES_JSON = RAW_DIR / "IN_category_id.json"


def _load_categories(path: Path) -> pd.DataFrame:
    """Parse IN_category_id.json into a DataFrame with columns id, category_name."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    records = [
        {"category_id": int(item["id"]), "category_name": item["snippet"]["title"]}
        for item in raw["items"]
    ]
    return pd.DataFrame(records)


def load_raw(path: Path = VIDEOS_CSV) -> pd.DataFrame:
    """Read the raw CSV with minimal parsing — returns all 37 352 rows."""
    df = pd.read_csv(
        path,
        encoding="utf-8",
        encoding_errors="replace",
        dtype={
            "video_id": str,
            "trending_date": str,
            "title": str,
            "channel_title": str,
            "category_id": int,
            "publish_time": str,
            "tags": str,
            "views": int,
            "likes": int,
            "dislikes": int,
            "comment_count": int,
            "thumbnail_link": str,
            "comments_disabled": str,
            "ratings_disabled": str,
            "video_error_or_removed": str,
            "description": str,
        },
    )
    return df


def clean(df: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning steps.  Returns a deduped DataFrame (~16 307 rows).
    """
    # 1. Parse trending_date  (format: YY.DD.MM  e.g. '17.14.11' → 2017-11-14)
    df["trending_date"] = pd.to_datetime(
        df["trending_date"], format="%y.%d.%m", errors="coerce"
    )

    # 2. Parse publish_time
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")

    # 3. Boolean columns
    for col in ("comments_disabled", "ratings_disabled", "video_error_or_removed"):
        df[col] = df[col].str.upper().map({"TRUE": True, "FALSE": False})

    # 4. Fill missing description
    df["description"] = df["description"].fillna("")

    # 5. Normalise tags — treat '[none]' as empty string
    df["tags"] = df["tags"].where(df["tags"] != "[none]", "")

    # 6. Drop broken / removed videos
    df = df[df["video_error_or_removed"] == False].copy()

    # 7. Drop exact duplicate rows
    df = df.drop_duplicates()

    # 8. Sort by trending_date so the FIRST appearance per video is kept
    df = df.sort_values("trending_date", ascending=True)

    # 9. Deduplicate to first trending snapshot per video_id
    df = df.drop_duplicates(subset=["video_id"], keep="first").reset_index(drop=True)

    # 10. Merge category names
    df = df.merge(categories, on="category_id", how="left")

    return df


def load_clean(save: bool = True) -> pd.DataFrame:
    """
    Full pipeline: raw → cleaned → saved to data/processed/videos_clean.parquet
    Returns the cleaned DataFrame.
    """
    categories = _load_categories(CATEGORIES_JSON)
    df = load_raw(VIDEOS_CSV)
    df = clean(df, categories)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out = PROCESSED_DIR / "videos_clean.csv"
        df.to_csv(out, index=False)
        print(f"Saved {len(df):,} rows → {out}")

    return df


if __name__ == "__main__":
    df = load_clean(save=True)
    print(df.shape)
    print(df.dtypes)
    print(df[["video_id", "trending_date", "publish_time", "views", "category_name"]].head())
