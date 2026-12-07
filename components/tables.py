"""Tabular rendering for recent public video data."""

import pandas as pd
import streamlit as st


def recent_videos(rows: list[dict], limit: int = 10) -> None:
    frame = pd.DataFrame(rows)
    if frame.empty:
        st.info("No recent public videos are available for this channel.")
        return
    frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
    for col in ("views", "likes", "comments_count"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.sort_values("published_at", ascending=False).head(limit).copy()
    frame["Published"] = frame["published_at"].dt.strftime("%b %d, %Y").fillna("Unavailable")
    frame = frame.rename(columns={"title": "Video", "views": "Views", "likes": "Likes", "comments_count": "Comments"})
    st.dataframe(frame[["Video", "Published", "Views", "Likes", "Comments"]], use_container_width=True, hide_index=True)
