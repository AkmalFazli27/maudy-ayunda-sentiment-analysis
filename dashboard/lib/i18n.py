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
        "nav.model": "Model Evaluation",
        "sidebar.dataset": "{tweets} tweets · {queries} queries · {batches} batches · {dates}",
        "sidebar.review": "{count} rows flagged for review",
        "sidebar.model_card": "Model card on Hugging Face",
        "sidebar.language": "Language",
        "overview.title": "What the corpus actually contains",
        "overview.lede": "Tweets collected with controversy keywords. Read every share below as a property of the query, not of the public.",
        "overview.kpi.tweets": "Tweets",
        "overview.kpi.negative": "Negative",
        "overview.kpi.queries": "Queries",
        "overview.kpi.queries_help": "19 batches remain in the corpus after cross-query de-duplication.",
        "overview.kpi.flagged": "Flagged for review",
        "overview.kpi.flagged_help": "Labels marked needs_review. The chart toggle excludes them.",
        "overview.range": "{dates} · {batches} query batches in the corpus",
        "overview.hero.title": "Sentiment composition by query group",
        "overview.toggle.confident": "Only high-confidence labels",
        "overview.toggle.help": "Drops the 299 rows flagged needs_review. Small groups shrink further; that is the point.",
        "overview.hero.caption": "Each bar aggregates one or more search queries; the table below lists all of them. Differences partly reflect the keywords used to collect the tweets, not only the authors' stance.",
        "overview.reading": "The same dataset answers {high:.1f}% negative for **{high_group}** and {low:.1f}% for **{low_group}**. That gap is a property of the questions we asked, not a finding about the public.",
        "overview.sampling.title": "How the corpus was collected",
        "overview.sampling.caption": "Collected counts come from the scraping manifest. Labeling and cross-query de-duplication reduce {collected} scraped items to {labeled} labeled tweets; {modeled} remain in the modeling set.",
        "overview.sampling.batch": "Batch",
        "overview.sampling.query": "Search query",
        "overview.sampling.cap": "Cap",
        "overview.sampling.collected": "Collected",
        "overview.sampling.labeled": "Labeled",
        "overview.sampling.modeled": "In corpus",
        "overview.sampling.capped": "Hit cap",
        "overview.notes.title": "Method notes"
    },
    "id": {}
}

LABEL_ORDER = ["negative", "netral", "positive"]
LABEL_DISPLAY = {
    "en": {"negative": "Negative", "netral": "Neutral", "positive": "Positive"},
    "id": {"negative": "Negatif", "netral": "Netral", "positive": "Positif"}
}
LABEL_COLOR = {"negative": "#C0392B", "netral": "#95A5A6", "positive": "#2E8B57"}

GROUP_DISPLAY = {
    "en": {
        "privilege": "Privilege / elite / napak tanah",
        "tone_deaf": "Tone deaf",
        "no_name_issue": "Issue without her name",
        "berita_buruk": "News framing",
        "mindfulness": "Mindfulness",
        "minta_maaf": "Apology / clarification"
    },
    "id": {
        "privilege": "Privilege / elite / napak tanah",
        "tone_deaf": "Tone deaf",
        "no_name_issue": "Isu tanpa namanya",
        "berita_buruk": "Bingkai berita",
        "mindfulness": "Mindfulness",
        "minta_maaf": "Permintaan maaf / klarifikasi"
    }
}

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

def group_name(key: str, *, lang: str | None = None) -> str:
    language = lang or current()
    table = GROUP_DISPLAY.get(language, GROUP_DISPLAY[DEFAULT])
    return table.get(key, key)

def fmt_int(value: int, *, lang: str | None = None) -> str:
    language = lang or current()
    grouped = f"{value:,}"
    return grouped.replace(",", ".") if language == "id" else grouped