"""Enterprise AI Platform: Streamlit frontend.

Run with:  streamlit run frontend/streamlit_app.py
The backend must be running (see README); its URL comes from BACKEND_URL.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so local modules import from any CWD

import navigation  # noqa: E402

st.set_page_config(page_title="Enterprise AI Platform", page_icon="🧠", layout="wide")
navigation.build().run()
