"""Socially creator analytics dashboard using current public YouTube data."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from components.charts import recent_views, upload_cadence
from components.header import page_header, topbar
from components.metric_cards import channel_metrics, format_count
from components.sidebar import render_sidebar
from components.tables import recent_videos
from src.data_collection.youtube_api import YouTubeAPIError
from src.preprocessing.channel_preprocessing import channel_observations, preprocess, recommendations
from src.models.engagement_prediction import RESEARCH_V2_MODEL_PATH, load_model, make_prediction
from src.services.youtube_service import fetch_channel_snapshot

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="Socially · Creator Intelligence", page_icon="◉", layout="wide")
ASSETS = Path(__file__).resolve().parent / "assets"
st.markdown(f"<style>{(ASSETS / 'styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.markdown("""<style>
div[data-testid="stMetric"] { background:#fff; padding:18px; border:1px solid #E2E8F0; border-radius:15px; }
div.stButton > button[kind="primary"], .stFormSubmitButton > button { background:#C65D32; border-color:#C65D32; color:#fff; border-radius:10px; font-weight:600; }
.hero-note { color:#64748B; margin-top:-10px; margin-bottom:22px; }
.channel-handle { color:#64748B; font-size:13px; }
.trust-note { padding:12px 14px; background:#fff; border:1px solid #E2E8F0; border-radius:11px; color:#64748B; font-size:12px; }
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_dashboard_data(identifier: str, limit: int = 30):
    """Fetch recent public channel fields; keep cache only in process memory."""
    return fetch_channel_snapshot(identifier, video_limit=limit)


page = render_sidebar()
topbar(page)


def channel_loader(key: str):
    with st.container(border=True):
        copy, controls = st.columns([1.05, 1.25], vertical_alignment="center")
        copy.markdown("<div class='eyebrow'>PUBLIC CHANNEL ANALYSIS</div>", unsafe_allow_html=True)
        copy.subheader("Understand any YouTube channel")
        copy.caption("Enter a public handle to view channel information and recent uploads.")
        with controls:
            with st.form(f"fetch_{key}"):
                input_col, action_col = st.columns([1.3, .9], vertical_alignment="bottom")
                identifier = input_col.text_input(
                    "YouTube channel handle",
                    value="@mkbhd",
                    key=key,
                    placeholder="@channel",
                    label_visibility="collapsed",
                )
                submitted = action_col.form_submit_button(
                    "Analyze channel  ›", type="primary", use_container_width=True
                )
            st.caption("Recent sample is capped at 30 public uploads.")
        if submitted:
            try:
                with st.spinner("Fetching current public YouTube data..."):
                    st.session_state[f"{key}_data"] = fetch_dashboard_data(identifier, 30)
            except (YouTubeAPIError, ValueError) as exc:
                st.error(str(exc))
    return st.session_state.get(f"{key}_data", (None, None))


if page == "Overview":
    page_header("Your creator journey, powered by intelligence.", "Understand channel performance and discover practical next steps from public data.")
    channel, rows = channel_loader("channel_input")
    if channel:
        with st.container(border=True):
            profile, action = st.columns([5, 1], vertical_alignment="center")
            name = channel.get("channel_name") or "Public channel"
            safe_name = escape(name)
            safe_channel_id = escape(str(channel.get("channel_id") or ""))
            description = escape(channel.get("channel_description") or "Public channel information and recent uploads.")
            initials = "".join(part[0] for part in name.split()[:2]).upper() or "YT"
            profile.markdown(
                f"<div class='profile-card'><div class='channel-avatar'>{escape(initials)}</div><div><div class='channel-name'>{safe_name} <span class='badge youtube-badge'>YouTube</span></div><div class='channel-handle'>{safe_channel_id}</div><div class='profile-description'>{description}</div><div class='refresh-status'>Fetched just now | public channel data</div></div></div>",
                unsafe_allow_html=True,
            )
            action.link_button("View channel", f"https://www.youtube.com/channel/{channel.get('channel_id')}", use_container_width=True)
        recent_frame = pd.DataFrame(rows)
        published = pd.to_datetime(recent_frame.get("published_at", pd.Series(dtype=str)), utc=True, errors="coerce")
        uploads_28d = int((published >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=28)).sum())
        channel_metrics(channel, uploads_28d)
        left, right = st.columns([1.6, 1])
        with left, st.container(border=True):
            st.subheader("Recent video performance")
            st.caption("Public view counts for fetched uploads")
            recent_views(rows)
        with right, st.container(border=True):
            st.subheader("Upload activity")
            st.caption("Based on this recent-video sample")
            count, median_gap, latest = upload_cadence(rows)
            st.metric("Videos in sample", count)
            st.metric("Median gap between uploads", median_gap)
            if latest:
                st.caption(f"Latest sampled upload · {latest}")
        with st.container(border=True):
            st.subheader("Recent videos")
            st.caption("Latest public uploads returned by YouTube")
            recent_videos(rows, 10)
        st.caption("Counts are current public snapshots. Missing, hidden, or disabled statistics remain unavailable, not zero. API data is cached in memory for one hour and should be refreshed or deleted within 30 days.")

elif page == "Engagement Prediction":
    page_header("Predict Before You Publish", "Estimate the observed likes-to-views ratio for the historical trending-video population.")
    st.warning("Research V2 uses only publication-time fields and channel history with targets observed before publication. It was trained on India trending videos, not ordinary uploads; this is a historical-population estimate, not a guaranteed future result.")
    try:
        model = load_model(RESEARCH_V2_MODEL_PATH)
        form_col, result_col = st.columns([1, 1.08], gap="large")
        with form_col, st.container(border=True):
            st.subheader("Planned publication")
            st.caption("The model uses the planned publication time and optional previously observed channel history.")
            with st.form("prediction_form_v2"):
                publish_date = st.date_input("Planned publish date", value=datetime.now().date())
                time_col, history_col = st.columns(2)
                publish_hour = time_col.selectbox("Publish hour", list(range(24)), index=18, format_func=lambda hour: f"{hour:02d}:00")
                has_history = history_col.checkbox("I have prior channel history", value=False)
                channel_median = np.nan
                channel_count = 0
                if has_history:
                    channel_median = st.number_input("Historical median likes / views", min_value=0.0, value=0.03, format="%.4f", help="Use only engagement observations known before the planned publication date.")
                    channel_count = st.number_input("Number of prior observed videos", min_value=1, value=5)
                submitted = st.form_submit_button("Estimate observed ratio", type="primary", use_container_width=True)
            if submitted:
                publish_timestamp = pd.Timestamp(publish_date)
                features = {
                    "publish_hour": int(publish_hour),
                    "publish_dayofweek": int(publish_timestamp.dayofweek),
                    "publish_month": int(publish_timestamp.month),
                    "channel_median_eng": channel_median,
                    "channel_video_count": int(channel_count),
                }
                st.session_state["engagement_prediction_result_v2"] = make_prediction(model, features)
        with result_col:
            with st.container(border=True):
                st.markdown("<div class='eyebrow'>MODEL ESTIMATE</div>", unsafe_allow_html=True)
                st.subheader("Observed likes-to-views ratio")
                result = st.session_state.get("engagement_prediction_result_v2")
                if result is None:
                    st.markdown("<div class='prediction-empty'><div class='score-placeholder'>--<small>RATIO</small></div><div><h3>Ready when you are</h3><p>Enter the planned publication time and available historical channel context.</p></div></div>", unsafe_allow_html=True)
                else:
                    st.metric("Estimated likes / views", f"{result:.2%}")
                    st.caption("Inverse-transformed model estimate; not an expected view count or a guarantee.")
            with st.container(border=True):
                st.subheader("How to interpret this estimate")
                st.markdown("**Target**")
                st.caption("Likes divided by views at the dataset's first trending observation.")
                st.markdown("**Population**")
                st.caption("Historical India videos that appeared in the trending dataset. Results may not generalize to non-trending uploads.")
                st.markdown("**No channel history?**")
                st.caption("Leave history unchecked. The saved pipeline imputes missing median history from its training partition and uses a count of zero.")
            with st.expander("About Research V2"):
                st.caption("Final features: publication hour, weekday, month, previously observed channel median likes/views, and count of previously observed channel videos. Channel history used during training excludes the current video and observations too close to or after publication.")
    except FileNotFoundError:
        st.error("Research V2 model is not available yet. Run `python -m src.models.research_v2 train` to create it.")
    except Exception as exc:
        st.error(f"Could not load or run the Research V2 model: {exc}")

elif page == "Account Health":
    page_header("Understand Your Account Health", "Review channel activity and supported public observations. No composite health score is calculated.")
    channel, rows = channel_loader("health_channel_input")
    if channel:
        clean_channels, clean_videos = preprocess(pd.DataFrame([channel]), pd.DataFrame(rows))
        summary = channel_observations(clean_channels, clean_videos).iloc[0]
        with st.container(border=True):
            profile, _ = st.columns([5, 1], vertical_alignment="center")
            name = escape(channel.get("channel_name") or "Public channel")
            channel_id = escape(str(channel.get("channel_id") or ""))
            profile.markdown(f"<div class='profile-card'><div class='channel-avatar'>YT</div><div><div class='channel-name'>{name} <span class='badge youtube-badge'>YouTube</span></div><div class='channel-handle'>{channel_id}</div></div></div>", unsafe_allow_html=True)
        a, b, c, d = st.columns(4)
        a.metric("Videos observed", summary["videos_observed"])
        b.metric("Median views per video", format_count(summary["views_per_video_median"]))
        c.metric("Median likes per video", format_count(summary["likes_per_video_median"]))
        d.metric("Median comments per video", format_count(summary["comments_per_video_median"]))
        left, right = st.columns(2)
        with left, st.container(border=True):
            st.subheader("Channel activity")
            age = summary["recent_video_age_days"]
            st.metric("Age of latest sampled upload", f"{age:.0f} days" if pd.notna(age) else "Unavailable")
            cadence = summary["median_days_between_observed_uploads"]
            st.metric("Median gap between uploads", f"{cadence:.1f} days" if pd.notna(cadence) else "Insufficient dates")
        with right, st.container(border=True):
            st.subheader("Supported observations")
            for suggestion in recommendations(summary):
                st.info(suggestion)
        st.caption("Descriptive observations use only the sampled current public API data. They are not a validated measurement. Avoid storing derived summaries beyond the applicable policy window.")

else:
    content = {"Content Recommendations": ("Never run out of content ideas.", "Content recommendations will be added in a later project phase."), "Trend Forecasting": ("Understand what is gaining momentum.", "Trend forecasting will be added in a later project phase."), "AI Content Studio": ("Create with a little more clarity.", "AI content generation will be added in a later project phase.")}
    title, message = content[page]
    page_header(title, "Purpose-built creator tools from Socially.")
    with st.container(border=True):
        st.info(message)
