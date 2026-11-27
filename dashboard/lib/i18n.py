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

def current() -> str:
    return st.session_state.get("lang", DEFAULT)

def t(key: str, *, lang: str | None = None, **fmt) -> str:
    language = lang or current()
    table = STRINGS.get(language) or STRINGS[DEFAULT]
    text = table.get(key) or STRINGS[DEFAULT].get(key, key)
    return text.format(**fmt)

def label_name(label: str, *, lang: str | None = None) -> str:
    language = lang or current()
    return LABEL_DISPLAY.get(language, LABEL_DISPLAY[DEFAULT])[label]

def fmt_int(value: int, *, lang: str | None = None) -> str:
    language = lang or current()
    grouped = f"{value:,}"
    return grouped.replace(",", ".") if language == "id" else grouped