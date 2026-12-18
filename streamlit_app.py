"""Main entrypoint for Poisson Clone Studio (Streamlit multi-page studio)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure src/ layout resolves cleanly on Streamlit Community Cloud without editable pip install
_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from poisson_studio.ui.layout import render_sidebar_studio_status  # noqa: E402
from poisson_studio.ui.state import get_prepared_composite, init_studio_state  # noqa: E402

st.set_page_config(
    page_title="Poisson Clone Studio",
    page_icon=":material/layers:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize shared studio state once per user session
init_studio_state()

# Define top navigation across the 4 studio workspaces
pages = [
    st.Page(
        "app_pages/studio.py",
        title="Mask & compose",
        icon=":material/brush:",
        default=True,
    ),
    st.Page(
        "app_pages/solver_lab.py",
        title="Solver lab",
        icon=":material/tune:",
    ),
    st.Page(
        "app_pages/benchmarks.py",
        title="Benchmarks",
        icon=":material/analytics:",
    ),
    st.Page(
        "app_pages/architecture.py",
        title="Math & architecture",
        icon=":material/functions:",
    ),
]

active_page = st.navigation(pages, position="top")

# Live sidebar status synchronized from Module 1 across every page
prepared = get_prepared_composite()
st.session_state._current_prepared = prepared
render_sidebar_studio_status(prepared)

active_page.run()
