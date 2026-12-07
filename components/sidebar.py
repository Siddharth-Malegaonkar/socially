"""Workspace navigation and brand treatment."""

import streamlit as st
from pages.registry import PAGE_LABELS

PAGE_ICONS = {"Overview": "▦", "Engagement Prediction": "↗", "Account Health": "♡", "Content Recommendations": "♧", "Trend Forecasting": "⌁", "AI Content Studio": "✧"}


def render_sidebar() -> str:
    """Render the workspace sidebar and return the selected view."""
    with st.sidebar:
        logo, name = st.columns([1, 4], vertical_alignment="center")
        logo.image("assets/logo.svg", width=32)
        name.markdown("<div style='font-size:21px;font-weight:800;color:#334155;padding-top:4px'>Socially</div>", unsafe_allow_html=True)
        st.caption("WORKSPACE")
        active = st.session_state.get("socially_active_page", PAGE_LABELS[0])
        for item in PAGE_LABELS:
            if st.button(
                f"{PAGE_ICONS[item]}   {item}",
                key=f"nav_{item}",
                type="primary" if active == item else "secondary",
                use_container_width=True,
            ):
                active = item
                st.session_state["socially_active_page"] = item
        page = active
        st.divider()
        st.caption("PREFERENCES")
        st.markdown(
            "<div class='preference-link'>♙ &nbsp; Connected Accounts</div><div class='preference-link'>⚙ &nbsp; Settings</div><div class='preference-link'>? &nbsp; Help &amp; Support</div>",
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption("PUBLIC YOUTUBE SNAPSHOT")
        st.caption("Fetches current information from YouTube Data API.")
        st.markdown("<div class='sidebar-workspace'><div class='workspace-avatar'>SW</div><div><strong>Creator Workspace</strong><span>Public analytics</span></div></div>", unsafe_allow_html=True)
    return page
