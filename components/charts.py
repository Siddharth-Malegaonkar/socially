"""Chart rendering for current public channel snapshot data."""

import pandas as pd
import streamlit as st


def recent_views(rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    if frame.empty:
        st.info("No recent public videos are available for this channel.")
        return
    frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
    frame["views"] = pd.to_numeric(frame["views"], errors="coerce")
    chart = frame.dropna(subset=["published_at"]).sort_values("published_at").set_index("published_at")
    if chart.empty:
        st.info("Publication dates are unavailable for sampled videos.")
    else:
        st.bar_chart(chart["views"], color="#C65D32", height=280)


def upload_cadence(rows: list[dict]) -> tuple[int, str, str | None]:
    frame = pd.DataFrame(rows)
    dates = pd.to_datetime(frame.get("published_at", pd.Series(dtype=str)), utc=True, errors="coerce").dropna().sort_values()
    gaps = dates.diff().dt.total_seconds().dropna() / 86400
    median_gap = f"{gaps.median():.1f} days" if not gaps.empty else "Insufficient dates"
    latest = dates.max().strftime("%b %d, %Y") if not dates.empty else None
    return len(rows), median_gap, latest
