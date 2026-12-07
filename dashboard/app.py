# entrypoint: page config, navigation, sidebar
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))

from lib.artifacts import load
from lib.i18n import DEFAULT, LANGUAGES, fmt_int, t

MODEL_CARD = "https://huggingface.co/xiamengs/indobert-maudy-sentiment"

st.set_page_config(
    page_title="Maudy Ayunda · Sentiment",
    page_icon="🗣️",
    layout="wide"
)

if "lang" not in st.session_state:
    st.session_state["lang"] = DEFAULT

kpis = load("overview")["kpis"]

pages = [
    st.Page("views/1_overview.py", title=t("nav.overview"), icon="📊", default=True),
    st.Page("views/2_sentiment.py", title=t("nav.sentiment"), icon="💬"),
    st.Page("views/3_topics.py", title=t("nav.topics"), icon="🔠"),
    st.Page("views/4_model.py", title=t("nav.model"), icon="🧪")
]

navigation = st.navigation(pages)

with st.sidebar:
    st.caption(
        t(
            "sidebar.dataset",
            tweets=fmt_int(kpis["tweets"]),
            queries=fmt_int(kpis["queries"]),
            batches=fmt_int(kpis["batches"]),
            dates=kpis["date_range"]
        )
    )
    st.caption(t("sidebar.review", count=fmt_int(kpis["needs_review"])))
    st.link_button(t("sidebar.model_card"), MODEL_CARD)
    if len(LANGUAGES) > 1:
        st.radio(
            t("sidebar.language"),
            LANGUAGES,
            key="lang",
            horizontal=True,
            format_func=lambda code: code.upper(),
        )

navigation.run()