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
        "topics.table.capped": "Hit cap",
        "model.title": "Model evaluation & experimental record",
        "model.lede": "Symmetric comparison between the TF-IDF baseline and fine-tuned IndoBERTweet — hold-out test results, cross-validation selection, error analysis, and a live inference sandbox.",
        "model.tab.test": "Hold-out Test & Statistics",
        "model.tab.cv": "Experiments & CV Selection",
        "model.tab.errors": "Error Analysis & Negative Findings",
        "model.tab.sandbox": "Live Model Sandbox",
        "model.name.tfidf": "TF-IDF (LogReg)",
        "model.name.indobert": "IndoBERTweet",
        "model.kpi.tfidf": "TF-IDF Test Macro-F1",
        "model.kpi.tfidf_help": "95% percentile bootstrap CI [{lo:.4f}, {hi:.4f}] on n={n} test tweets; fit time {sec:.2f}s.",
        "model.kpi.indobert": "IndoBERTweet Test Macro-F1",
        "model.kpi.indobert_help": "95% percentile bootstrap CI [{lo:.4f}, {hi:.4f}] on n={n} test tweets (final_epochs={epochs}, lr={lr}).",
        "model.kpi.bootstrap": "Paired Bootstrap Δ",
        "model.kpi.bootstrap_help": "95% CI [{lo:+.4f}, {hi:+.4f}] across {n_boot} resamples; P(IndoBERTweet > TF-IDF) = {p_better:.1%}.",
        "model.kpi.mcnemar": "Exact McNemar p",
        "model.kpi.mcnemar_help": "Discordant test pairs: {n_a} only TF-IDF right vs. {n_b} only IndoBERTweet right.",
        "model.test.stat_takeaway": "IndoBERTweet improves hold-out macro-F1 by **+{delta:.4f}** (paired bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}], P(IndoBERTweet > TF-IDF) = **{p_better:.1%}**), because it lifts the scarce **positive** class from **0.000** to **0.263**. Meanwhile, exact McNemar is non-significant (p = **{mcnemar_p:.4f}**: {n_a} TF-IDF-only wins vs. {n_b} IndoBERTweet-only wins) because TF-IDF retains a slight edge on the majority negative class (0.917 vs. 0.894).",
        "model.per_class.title": "Per-class test F1 comparison",
        "model.per_class.caption": "Test support: Negative n={neg}, Neutral n={net}, Positive n={pos}. Balanced class weights were applied identically to both models.",
        "model.per_class.f1_axis": "F1 score",
        "model.cm.title": "Hold-out confusion matrices (n = 213)",
        "model.cm.caption": "Rows show true manual labels; columns show model predictions. TF-IDF predicts zero positive tweets on test, whereas IndoBERTweet recovers 5 of 16.",
        "model.cm.actual": "True label",
        "model.cm.predicted": "Predicted label",
        "model.oof.title": "OOF (n = 856) vs. Hold-out Test (n = 213) generalization gap",
        "model.oof.caption": "Comparing first-seed out-of-fold CV predictions against the untouched hold-out test set per class.",
        "model.oof.label_oof": "OOF (n=856)",
        "model.oof.label_test": "Test (n=213)",
        "model.oof.caveat": "The CV-to-test gap is class-size dependent: for IndoBERTweet, negative drops by only 0.010 (0.903 → 0.894) and neutral by 0.051 (0.729 → 0.678), whereas positive drops by 0.157 (0.421 → 0.263) because test contains only 16 positive rows vs. 66 in OOF. Never compare a new CV score against a frozen test score.",
        "model.protocol.title": "Experimental symmetry & anti-leakage protocol",
        "model.protocol.body": "- **Anti-leakage split:** `StratifiedGroupKFold(n_splits=5)` grouped by `conversationId` and normalized `core` text (**{groups_total}** leakage groups, max size {max_group}) → **{train_rows}** train ({groups_train} groups: {tr_neg} neg / {tr_net} neu / {tr_pos} pos) and **{test_rows}** hold-out test ({groups_test} groups: {te_neg} neg / {te_net} neu / {te_pos} pos).\n- **Symmetric inputs:** Both models consume the exact same `text_clean` column, identical `splits.csv` folds, and identical inverse-frequency `class_weights()`.\n- **One-shot test rule:** Model selection ran strictly on 5-fold CV; `--predict-test` opened the 213-row test set exactly once per model.",
        "model.tfidf_cv.title": "TF-IDF baseline grid search (12 configurations, 5-fold CV)",
        "model.tfidf_cv.caption": "Word 1–2grams + char_wb 3–5grams with sublinear TF. Error bars show ±1 SD across 5 folds; `logreg (C=0.5, min_df=2)` wins at 0.5680 ± 0.0411.",
        "model.sweep.title": "IndoBERTweet learning-rate sweep & seed×fold variance",
        "model.sweep.lr_title": "Mean CV macro-F1 (±1 SD, 15 runs each)",
        "model.sweep.runs_title": "All 15 final CV runs (3 seeds × 5 folds)",
        "model.sweep.run.lr2e5": "lr = 2e-5",
        "model.sweep.run.lr5e5": "lr = 5e-5 (sweep)",
        "model.sweep.run.final": "lr = 5e-5 (final)",
        "model.sweep.seed": "Seed {seed}",
        "model.sweep.caveat": "GPU training is non-deterministic: re-running the identical `lr=5e-5` config shifted individual seed×fold runs by 0.0165 on average (max 0.0441), moving the 15-run mean from 0.6734 to 0.6692. Treat CV deltas below ~0.03 as noise.",
        "model.curve.title": "Training dynamics & epoch selection (final 15 runs)",
        "model.curve.loss_title": "Mean train loss & validation macro-F1 by epoch",
        "model.curve.epoch_title": "Best epoch frequency across 15 runs",
        "model.curve.loss_axis": "Train loss",
        "model.curve.f1_axis": "Validation macro-F1",
        "model.curve.epoch_axis": "Epoch",
        "model.curve.count_axis": "Runs achieving best val F1",
        "model.curve.caption": "Training loss drops steadily from 0.9849 to 0.1744 while mean validation macro-F1 climbs from 0.5515 to 0.6635. The median best epoch across the 15 runs (`final_epochs = {median_epoch}`) was used when refitting on all 856 training rows for test.",
        "model.err.agreement_title": "Hold-out test agreement (n = 213)",
        "model.err.slice_title": "Macro-F1 by label confidence slice",
        "model.err.bucket.both_ok": "Both correct",
        "model.err.bucket.tfidf_only": "TF-IDF only correct",
        "model.err.bucket.indobert_only": "IndoBERTweet only correct",
        "model.err.bucket.both_wrong": "Both wrong",
        "model.err.slice.confident": "High-confidence (needs_review=False, n={n})",
        "model.err.slice.flagged": "Flagged (needs_review=True, n={n})",
        "model.err.slice_takeaway": "IndoBERTweet's gain concentrates on clean, high-confidence labels (**0.6299 vs. 0.5474**, **+{delta_conf:.4f}**). On the 60 ambiguous `needs_review` test rows, both models plateau near **0.49** macro-F1 (0.4946 vs. 0.4885) — showing a human-ambiguity ceiling rather than model capacity.",
        "model.err.samples_title": "Curated disagreement examples from hold-out test",
        "model.err.samples_caption": "Cleaned text (`clean_text()`, no usernames or tweet IDs) illustrating where the models diverge or fail together.",
        "model.err.filter": "Filter by outcome bucket",
        "model.err.filter_all": "All buckets",
        "model.err.true_label": "True",
        "model.err.pred_tfidf": "TF-IDF",
        "model.err.pred_indobert": "IndoBERTweet",
        "model.neg_findings.title": "What didn't work (negative findings & engineering lessons)",
        "model.neg_findings.body": "- **Positive-class threshold tuning failed to generalize:** Tuning a decision threshold on positive probabilities via nested CV beat `argmax` in **0 / 5 folds** on out-of-fold validation — so standard `argmax` was kept untouched.\n- **Validation/test DataLoader ordering bug caught early:** Using `shuffle=True` on evaluation DataLoaders silently misaligns predictions to tweet IDs; keeping `shuffle=False` (plus ID-sorted alignment) is mandatory for valid paired tests.\n- **Character n-grams did not dominate top linear weights:** Despite including `char_wb` 3–5grams in the TF-IDF FeatureUnion, 60/60 top positive coefficients came from word 1–2grams.",
        "model.sandbox.title": "Interactive side-by-side inference sandbox",
        "model.sandbox.lede": "Compare the refitted TF-IDF baseline and the public Hugging Face IndoBERTweet model (`xiamengs/indobert-maudy-sentiment`) on preset test cases or your own Indonesian/English text.",
        "model.sandbox.presets_label": "Load a verification preset:",
        "model.sandbox.preset.tone_deaf": "Tone deaf criticism",
        "model.sandbox.preset.news": "News reporting style",
        "model.sandbox.preset.apology": "Apology / appreciation",
        "model.sandbox.preset.sarcasm": "Sarcasm (napak tanah)",
        "model.sandbox.input_label": "Tweet or comment text",
        "model.sandbox.input_placeholder": "Enter Indonesian or mixed Indonesian-English text to classify...",
        "model.sandbox.run_button": "Compare TF-IDF vs. IndoBERTweet",
        "model.sandbox.empty_warning": "Please enter non-empty text (after cleaning) before running inference.",
        "model.sandbox.cleaned_label": "Preprocessed input (`clean_text`)",
        "model.sandbox.prediction_label": "Predicted class: **{pred}** ({prob:.1%})",
        "model.sandbox.prob_axis": "Class probability",
        "model.sandbox.provenance": "**Demo model provenance:** Base `{base}`, `lr={lr}`, `final_epochs={epochs}`, `max_len={max_len}`, `batch_size={batch_size}`, `seed={seed}`, trained on all **{train_rows}** train rows. {note} First run downloads ~442 MB from Hugging Face."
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