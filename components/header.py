"""Page heading component."""

import streamlit as st


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f"<div class='hero-note'>{subtitle}</div>", unsafe_allow_html=True)


def topbar(active_page: str) -> None:
    """Render the workspace breadcrumb and current YouTube data source."""
    left, right = st.columns([2.4, 1], vertical_alignment="center")
    left.markdown(f"<div class='workspace-crumb'><span class='menu-trigger'>☰</span><span>Workspace</span><b>›</b><strong>{active_page}</strong></div>", unsafe_allow_html=True)
    right.markdown("<div class='source-pill'><span class='youtube-mark'>▶</span> YouTube Data API <span>⌄</span></div>", unsafe_allow_html=True)


def topbar(active_page: str) -> None:
    """Render the reference UI's compact workspace breadcrumb and source badge."""
    left, right = st.columns([2.4, 1], vertical_alignment="center")
    left.markdown(
        f"<div class='workspace-crumb'><span>Workspace</span><b>›</b><strong>{active_page}</strong></div>",
        unsafe_allow_html=True,
    )
    right.markdown(
        "<div class='source-pill'><span class='youtube-mark'>▶</span> YouTube Data API <span>⌄</span></div>",
        unsafe_allow_html=True,
    )
