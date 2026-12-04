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
        "overview.notes.title": "Method notes",
        "sentiment.title": "Where the negativity concentrates",
        "sentiment.lede": "Two checks decide whether the six-way gap is real: does it survive removing the uncertain labels, and do the words themselves carry the signal?",
        "sentiment.confidence.title": "Check 1 - removing the uncertain labels",
        "sentiment.all_labels": "All labels",
        "sentiment.confident_labels": "High-confidence only",
        "sentiment.confidence.caption": "Each line compares a group's negative share before and after dropping rows flagged needs_review. The pair of numbers after each group is the row count before and after.",
        "sentiment.confidence.reading": "The order holds. **{group}** loses {flagged:.1f}% of its rows and keeps its rank; the lowest group stays at {low:.1f}% negative once the flagged rows are gone. Filtering moves the levels, not the ranking.",
        "sentiment.keyword.title": "Check 2 - do the words explain it?",
        "sentiment.keyword.caption": "Each line is the within-batch difference in negative share between tweets containing the word and tweets that do not, computed only in batches with at least five rows on each side. The number after each term is the difference pooled across the whole corpus.",
        "sentiment.keyword.reading": "Every range crosses zero. The only term that moves the pooled rate is **maaf**, and it is the vocabulary the apology queries were built around - the effect belongs to the query, not to the word.",
        "sentiment.matrix.title": "The matrix behind the charts",
        "sentiment.matrix.group": "Group",
        "sentiment.matrix.rows": "Rows",
        "sentiment.matrix.flagged": "Flagged %"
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