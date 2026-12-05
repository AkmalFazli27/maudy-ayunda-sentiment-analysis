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
        "common.takeaway": "Key takeaway",
        "common.caveat": "Methodological caveat",
        "overview.title": "What the corpus actually contains",
        "overview.lede": "Tweets collected with controversy keywords. Read every share below as a property of the query, not of the public.",
        "overview.context.title": "Case context & key research takeaways",
        "overview.context.body": "In September 2026, Maudy Ayunda's video *\"Mindfulness in the Age of Bad News\"* drew backlash on X/Twitter from users who saw the framing as detached from economic and ecological crises. Rather than treating keyword-scraped tweets as a poll, this research tracks both **how query framing shapes observed sentiment** and **how TF-IDF vs. IndoBERTweet model the resulting imbalanced text**.",
        "overview.takeaways.title": "Key takeaways",
        "overview.takeaway.sampling.title": "1. Query-driven gap",
        "overview.takeaway.sampling.body": "Negative share ranges from **90.7%** (*privilege*) down to **27.5%** (*apology/clarification*) within the same corpus — sampling design dominates aggregate sentiment.",
        "overview.takeaway.discourse.title": "2. Context beats keywords",
        "overview.takeaway.discourse.body": "Within batches, single words do not explain negativity (every keyword delta range crosses zero). Sarcasm and indirect criticism require sentence-level context.",
        "overview.takeaway.modeling.title": "3. IndoBERTweet vs. TF-IDF",
        "overview.takeaway.modeling.body": "On the 213-tweet hold-out test, IndoBERTweet reaches **0.6116** macro-F1 vs. TF-IDF's **0.5318** (+0.0798, paired bootstrap 95% CI [+0.0029, +0.1630]), lifting positive-class F1 from 0.000 to 0.263.",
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
        "overview.hero.coverage": "The six framing groups above cover **{shown}** of **{total}** modeled tweets; the remaining **{other}** sit in 10 broader or smaller batches (expanded below).",
        "overview.reading": "The same dataset answers {high:.1f}% negative for **{high_group}** and {low:.1f}% for **{low_group}**. That gap is a property of the questions we asked, not a finding about the public.",
        "overview.unlisted.title": "Remaining {count} tweets outside the 6 main framing groups",
        "overview.unlisted.summary": "Across these 10 broader or smaller batches (led by `maudy_short`, n=181), **{neg:.1f}%** are negative ({n_conf} high-confidence rows). They are excluded from the 6-group comparison to avoid mixing broad catch-all queries with single-framing queries.",
        "overview.unlisted.batch": "Batch",
        "overview.unlisted.rows": "Rows",
        "overview.unlisted.neg": "Negative %",
        "overview.unlisted.net": "Neutral %",
        "overview.unlisted.pos": "Positive %",
        "overview.funnel.title": "Data pipeline & anti-leakage funnel",
        "overview.funnel.caption": "Filtering from raw Apify scrapes down to the clean, de-duplicated modeling corpus.",
        "overview.funnel.split_note": "**Excluded & split:** {uncertain} rows labeled `uncertain` (plus 7 text/label conflicts) were dropped before modeling. The remaining 1,069 tweets were split via `StratifiedGroupKFold` across **{groups_total}** leakage groups (same `conversationId` or normalized text, max size {max_size}) into **{train}** train ({groups_train} groups) and **{test}** hold-out test ({groups_test} groups).",
        "overview.stage.scraped": "Scraped (23 queries)",
        "overview.stage.merged": "Merged raw rows",
        "overview.stage.deduped": "Unique tweets (deduped)",
        "overview.stage.labeled": "Manually labeled",
        "overview.stage.modeled": "Modeling corpus",
        "overview.timeline.title": "Daily corpus trajectory ({dates})",
        "overview.timeline.caption": "Modeled tweet volume by sentiment (bars) and daily negative share (dashed line), in Asia/Jakarta time.",
        "overview.timeline.caveat": "Daily volume spikes partly reflect when keyword queries were targeted (most queries ran for 13–21 Sep, while two batches hit Apify item caps) rather than pure organic tweet volume.",
        "overview.timeline.neg_line": "Negative %",
        "overview.timeline.tweets_axis": "Tweets",
        "overview.timeline.neg_axis": "Negative share (%)",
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
        "sentiment.qc.title": "Why 299 tweets were flagged needs_review",
        "sentiment.qc.body": "Quality control flagged **{no_maudy}** tweets that use controversy keywords without naming Maudy Ayunda (`no_maudy_but_has_issue`), which explains why **{group}** drops from 206 to 32 rows (84.5% flagged) under the high-confidence filter.",
        "sentiment.qc.reason_col": "QC flag reason",
        "sentiment.qc.count_col": "Flagged rows (pre-modeling)",
        "sentiment.qc.reason.no_maudy_but_has_issue": "Issue keywords without Maudy's name",
        "sentiment.qc.reason.short_lt40": "Very short text (< 40 chars)",
        "sentiment.qc.reason.duplicate_text_norm": "Near-duplicate normalized text",
        "sentiment.qc.reason.maudy_without_issue_kw": "Mentions Maudy without issue keywords",
        "sentiment.keyword.title": "Check 2 - do the words explain it?",
        "sentiment.keyword.caption": "Each line is the within-batch difference in negative share between tweets containing the word and tweets that do not, computed only in batches with at least five rows on each side. The number after each term is the difference pooled across the whole corpus.",
        "sentiment.keyword.reading": "Every range crosses zero. The only term that moves the pooled rate is **maaf**, and it is the vocabulary the apology queries were built around - the effect belongs to the query, not to the word.",
        "sentiment.matrix.title": "The matrix behind the charts",
        "sentiment.matrix.group": "Group",
        "sentiment.matrix.rows": "Rows",
        "sentiment.matrix.neg": "Negative %",
        "sentiment.matrix.net": "Neutral %",
        "sentiment.matrix.pos": "Positive %",
        "sentiment.matrix.counts": "Counts (Neg / Neu / Pos)",
        "sentiment.matrix.flagged": "Flagged %",
        "sentiment.imbalance.title": "Bridge to modeling: severe class imbalance & excluded uncertain tweets",
        "sentiment.imbalance.caption": "Distribution of the 1,069 modeling rows alongside the 229 rows labeled `uncertain` that were intentionally excluded prior to splitting.",
        "sentiment.imbalance.uncertain": "Uncertain (excluded)",
        "sentiment.imbalance.takeaway": "Positive tweets make up only **{pos_n} rows (7.7%)** of the modeling corpus — leaving **{pos_train}** examples for 5-fold CV training and just **{pos_test}** in the hold-out test set. This scarcity explains why accuracy is misleading and macro-F1 is the primary evaluation metric.",
        "sentiment.samples.title": "What the text actually looks like (cleaned examples)",
        "sentiment.samples.caption": "Representative tweets after Layer-1 normalization (`clean_text()`: lowercased, URLs and `@mentions` stripped; no usernames or tweet IDs shown).",
        "sentiment.samples.flagged_yes": "Flagged: needs_review",
        "sentiment.samples.flagged_no": "High confidence",
        "sentiment.samples.batch": "Batch",
        "sentiment.samples.role.negative_criticism": "Criticism (tone-deaf framing)",
        "sentiment.samples.role.neutral_apology": "Neutral reporting / discussion",
        "sentiment.samples.role.positive_defense": "Positive / defensive stance",
        "sentiment.samples.role.flagged_no_name": "Flagged issue tweet without her name",
        "topics.title": "What lexical signals separate the classes",
        "topics.lede": "Strongest word features learned by the TF-IDF baseline, how shared text cleaning shapes them, and how the 23 scraping queries map into five framing categories.",
        "topics.features.title": "Top discriminative TF-IDF terms per class",
        "topics.features.top_n": "Terms shown per class",
        "topics.features.caption": "Positive logistic regression coefficients from the selected TF-IDF baseline ({model}, C={c}, min_df={min_df}; word 1–2grams + char_wb 3–5grams). All {word_count}/{total} exported top features are word n-grams — no character n-gram entered the top 20 of any class.",
        "topics.features.weight_axis": "LogReg weight",
        "topics.features.takeaway": "**Negative** cues are personal, confrontational, and issue-specific (`ga`, `tanah`, `kamu`, `kalimantan`, `napak tanah`). **Neutral** cues reflect third-person news reporting (`soal`, `netizen`, `disebut`, `klarifikasi`, `dinilai`). **Positive** cues are mostly function words (`lebih`, `nya`, `kita`, `opini`) because `clean_text.py` keeps stopwords and positive stances are expressed contextually — previewing why bag-of-words TF-IDF scores 0.000 positive F1 on hold-out test and why fine-tuning IndoBERTweet is necessary.",
        "topics.prep.title": "Shared Layer-1 preprocessing symmetry (clean_text.py)",
        "topics.prep.caption": "Both TF-IDF and IndoBERTweet consume the exact same normalized text_clean column so their evaluation remains symmetric.",
        "topics.prep.applied_title": "Applied transformations",
        "topics.prep.applied_items": "- HTML entity unescape & smart-quote/dash normalization\n- Lowercasing + Unicode NFC normalization\n- Strip URLs (`http(s)`, `www`, `t.co`) and `@mentions`\n- Unwrap `#hashtag` text (keep the word, drop `#`)\n- Cap 3+ repeated letters to 2 (e.g. `bagusss` → `baguss`)",
        "topics.prep.kept_title": "Deliberately preserved",
        "topics.prep.kept_items": "- **No** slang dictionary or lexical rewriting\n- **No** stemming or lemmatization\n- **No** stopword removal\n- Negation cues (`ga`, `tidak`, `bukan`, `jangan`) kept intact",
        "topics.framing.title": "Query framing explorer (23 queries → 5 categories)",
        "topics.framing.caption": "Collected raw items versus final rows retained in the 1,069-tweet modeling corpus after cross-query deduplication and manual labeling.",
        "topics.framing.collected": "Collected",
        "topics.framing.modeled": "In modeling corpus",
        "topics.framing.filter": "Filter by framing category",
        "topics.framing.all": "All categories",
        "topics.framing.caveat": "Four queries (`mindfulness_15`, `mindfulness_17`, `mindfulness_18`, `video_title`) contribute 0 rows to the final corpus after deduplication and labeling, while two broad queries (`maudy_short`, `berita_buruk`) hit their Apify caps.",
        "topics.framing.cat.direct_criticism": "Direct criticism (privilege / tone deaf / empathy)",
        "topics.framing.cat.news_video": "News & video title framing",
        "topics.framing.cat.apology": "Apology & clarification",
        "topics.framing.cat.indirect": "Indirect issue (without her name)",
        "topics.framing.cat.mindfulness_general": "General mindfulness & timeline",
        "topics.table.batch": "Batch",
        "topics.table.framing": "Framing",
        "topics.table.query": "Search query",
        "topics.table.collected": "Collected",
        "topics.table.labeled": "Labeled",
        "topics.table.modeled": "In corpus",
        "topics.table.yield": "Yield %",
        "topics.table.capped": "Hit cap"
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