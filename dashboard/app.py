# entrypoint: page config, navigation, sidebar
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))

from lib.artifacts import load
from lib.i18n import LANGUAGES, fmt_int, set_lang, t

MODEL_CARD = "https://huggingface.co/xiamengs/indobert-maudy-sentiment"

st.set_page_config(
    page_title="Maudy Ayunda · Sentiment",
    page_icon="🗣️",
    layout="wide"
)

kpis = load("overview")["kpis"]

pages = [
    st.Page("views/1_overview.py", title=t("nav.overview"), icon="📊", default=True),
    st.Page("views/2_sentiment.py", title=t("nav.sentiment"), icon="💬"),
    st.Page("views/3_topics.py", title=t("nav.topics"), icon="🔠"),
    st.Page("views/4_model.py", title=t("nav.model"), icon="🧪")
]

navigation = st.navigation(pages)