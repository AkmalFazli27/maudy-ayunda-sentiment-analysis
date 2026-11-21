"""all UI text lives here so adding Indonesian stays a data change.

Pages call t("key") and label_name(label); no page should contain a
user-facing string. Add "id" to LANGUAGES once STRINGS["id"] is filled:
missing keys fall back to English, so a translation can ship partial.
"""
from __future__ import annotations

import streamlit as st

DEFAULT = "en"
LANGUAGES = ("en",)

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "nav.overview": "Overview",
        "nav.sentiment": "Sentiment",
        "nav.topics": "Topics",
        "nav.model": "Model evaluation",
        "sidebar.dataset": "{tweets} tweets · {queries} queries · {batches} batches · {dates}",
        "sidebar.review": "{count} rows flagged needs_review",
        "sidebar.model_card": "Model card on Hugging Face",
        "sidebar.language": "Language"
    },
    "id": {}
}

LABEL_ORDER = ["negative", "netral", "positive"]
LABEL_DISPLAY = {
    "en": {"negative": "Negative", "netral": "Neutral", "positive": "Positive"},
    "id": {"negative": "Negatif", "netral": "Netral", "positive": "Positif"}
}
LABEL_COLOR = {"negative": "#C0392B", "netral": "#95A5A6", "positive": "#2E8B57"}

def set_lang(code: str) -> None:
    if code not in STRINGS:
        raise ValueError(f"Unknown language: {code!r}")
    st.session_state["lang"] = code

def fmt_int(n: int, lang: str = DEFAULT) -> str:
    return f"{n:,}"