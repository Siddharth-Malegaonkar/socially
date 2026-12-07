"""Channel metric card helpers."""

import pandas as pd
import streamlit as st


def format_count(value) -> str:
    return "Unavailable" if value is None or pd.isna(value) else f"{int(value):,}"


def channel_metrics(channel: dict, recent_video_count: int) -> None:
    cols = st.columns(4)
    cols[0].metric("Subscribers", format_count(channel.get("subscriber_count")), help="Hidden or unavailable if suppressed by the channel.")
    cols[1].metric("Total channel views", format_count(channel.get("total_views")))
    cols[2].metric("Total videos", format_count(channel.get("video_count")))
    cols[3].metric("Recent uploads fetched", recent_video_count)
