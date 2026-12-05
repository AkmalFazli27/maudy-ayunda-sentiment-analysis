"""
build dashboard JSON artifacts from frozen project data
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from sklearn.metrics import confusion_matrix
from modeling.common import load_dataset

OUT = ROOT / "dashboard" / "data"
LABELS = ["negative", "netral", "positive"]

QUERY_GROUPS = {
    "privilege": ["privilege", "elit", "napak_tanah"],
    "tone_deaf": ["tone_deaf"],
    "no_name_issue": ["no_name_issue"],
    "berita_buruk": ["berita_buruk"],
    "mindfulness": ["mindfulness_13"],
    "minta_maaf": ["minta_maaf", "minta_maaf_ext"]
}

# `napak tanah` and `elit` are excluded: both are query names, so their presence
# mostly restates the sampling design instead of measuring anything about the text
KEYWORDS = {
    "tone deaf": r"tone\s*deaf",
    "maaf": r"maaf",
    "privilege": r"privilege|privilese|hak istimewa",
    "mindfulness": r"mindfulness",
}

MIN_SIDE = 5  # rows needed on each side inside a batch before a delta is computed

CURATED_SAMPLES = [
    ("negative_criticism", "2099016961661583393"),
    ("neutral_apology", "2099322276378542580"),
    ("positive_defense", "2100060286023778676"),
    ("flagged_no_name", "2099091752313651204"),
]

QUERY_FRAMING = {
    "direct_criticism": [
        "tone_deaf", "privilege", "napak_tanah", "elit",
        "nirempati", "tidak_peka_id", "buku_akses",
    ],
    "news_video": [
        "berita_buruk", "video_title", "video_title_strict", "video_title_context",
    ],
    "apology": [
        "minta_maaf", "minta_maaf_ext",
    ],
    "indirect": [
        "no_name_issue",
    ],
    "mindfulness_general": [
        "maudy_short", "mindfulness_preblast", "mindfulness_13", "mindfulness_14",
        "mindfulness_15", "mindfulness_16", "mindfulness_17", "mindfulness_18",
        "mindfulness_19_20"
    ]
}

METHOD_NOTES = [
    "1,069 tweets were collected through 23 keyword queries; 19 query batches remain after de-duplication.",
    "Class proportions reflect that sampling design and cannot be read as public opinion.",
    "299 rows (28%) are flagged needs_review; the overview can be filtered to exclude them.",
    "This corpus captures the argument, not the audience: median likes are 0 in every class.",
]

def jnum(value) -> float:
    # percentage value, rounded, never nan
    x = float(value)
    return 0.0 if math.isnan(x) else round(x, 1)

def share(series: pd.Series) -> dict[str, float]:
    # share per label in percent, always all three keys
    fractions = series.value_counts(normalize=True) * 100
    return {label: jnum(fractions.get(label, 0.0)) for label in LABELS}

def counts(series: pd.Series) -> dict[str, int]:
    tallies = series.value_counts()
    return {label: int(tallies.get(label, 0)) for label in LABELS}

def neg_rate(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    return jnum((frame["sentiment_label"] == "negative").mean() * 100)

def write_json(name: str, payload: dict) -> None:
    path = OUT / f"{name}.json"
    text = json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    print(f"{path.name:<18} {len(text):>8,} chars")

def read_kv_report(path: Path) -> dict[str, str]:
    # read a two-column metric,value CSV report into a string dictionary
    frame = pd.read_csv(path, dtype={"metric": "string", "value": "string"})
    return {
        str(row.metric): "" if pd.isna(row.value) else str(row.value)
        for row in frame.itertuples()
        if not pd.isna(row.metric)
    }

def load_labeled_timestamps() -> pd.DataFrame:
    return pd.read_csv(
        ROOT / "data" / "interim" / "final_labeled.csv",
        dtype={"id": "string", "source_batch": "string"},
        usecols=["id", "source_batch", "createdAt"],
    )

def date_span(lab: pd.DataFrame | None = None) -> str:
    if lab is None:
        lab = load_labeled_timestamps()
    ts = pd.to_datetime(lab["createdAt"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    dates = ts.dt.tz_convert("Asia/Jakarta").dt.date
    lo, hi = dates.min(), dates.max()
    if (lo.year, lo.month) == (hi.year, hi.month):
        return f"{lo:%d}\u2013{hi:%d %b %Y}"
    return f"{lo:%d %b %Y} \u2013 {hi:%d %b %Y}"

def build_overview(
    df: pd.DataFrame,
    manifest: pd.DataFrame,
    span: str,
    labeled: pd.Series,
    modeled: pd.Series,
    labeled_timestamps: pd.DataFrame
) -> dict:
    composition = []
    for name, batches in QUERY_GROUPS.items():
        group = df[df["source_batch"].isin(batches)]
        confident = group[~group["needs_review"]]
        total = share(group["sentiment_label"])
        sure = share(confident["sentiment_label"])
        composition.append({
            "group": name,
            "n": int(len(group)),
            "neg": total["negative"],
            "net": total["netral"],
            "pos": total["positive"],
            "neg_confident": sure["negative"],
            "net_confident": sure["netral"],
            "pos_confident": sure["positive"],
            "n_confident": int(len(confident))
        })

    listed_batches = {b for batches in QUERY_GROUPS.values() for b in batches}
    other = df[~df["source_batch"].isin(listed_batches)]
    other_confident = other[~other["needs_review"]]
    other_share = share(other["sentiment_label"])
    other_sure = share(other_confident["sentiment_label"])
    other_batch_rows = []
    for batch_name, group in other.groupby("source_batch", sort=False):
        b_share = share(group["sentiment_label"])
        other_batch_rows.append({
            "batch": str(batch_name),
            "n": int(len(group)),
            "neg": b_share["negative"],
            "net": b_share["netral"],
            "pos": b_share["positive"]
        })
    other_batch_rows.sort(key=lambda r: (-r["n"], r["batch"]))
    unlisted_batches = {
        "n": int(len(other)),
        "n_confident": int(len(other_confident)),
        "neg": other_share["negative"],
        "net": other_share["netral"],
        "pos": other_share["positive"],
        "neg_confident": other_sure["negative"],
        "net_confident": other_sure["netral"],
        "pos_confident": other_sure["positive"],
        "batches": other_batch_rows,
    }

    kpis = {
        "tweets": int(len(df)),
        "queries": int(len(manifest)),
        "batches": int(df["source_batch"].nunique()),
        "pct_negative": neg_rate(df),
        "needs_review": int(df["needs_review"].sum()),
        "date_range": span
    }

    sampling = [
        {
            "batch": row.batch,
            "query": row.query,
            "max_items": int(row.max_items),
            "collected": int(row.actual_items),
            "labeled": int(labeled.get(row.batch, 0)),
            "modeled": int(modeled.get(row.batch, 0)),
            "capped": int(row.actual_items) >= int(row.max_items)
        }
        for row in manifest.itertuples()
    ]

    funnel = {
        "collected": sum(row["collected"] for row in sampling),
        "labeled": sum(row["labeled"] for row in sampling),
        "modeled": sum(row["modeled"] for row in sampling)
    }

    merge_df = pd.read_csv(ROOT / "data" / "reports" / "merge_report.csv")
    dedup_kv = read_kv_report(ROOT / "data" / "reports" / "dedup_report.csv")
    modeling_kv = read_kv_report(ROOT / "data" / "reports" / "modeling_dataset_report.csv")
    split_kv = read_kv_report(ROOT / "data" / "reports" / "split_report.csv")

    pipeline_stages = {
        "stages": [
            {"stage": "scraped", "n": int(funnel["collected"])},
            {"stage": "merged", "n": int(merge_df["row_count"].sum())},
            {"stage": "deduped", "n": int(dedup_kv["unique_out"])},
            {"stage": "labeled", "n": int(funnel["labeled"])},
            {"stage": "modeled", "n": int(modeling_kv["rows_out"])}
        ],
        "split": {
            "train": int(split_kv["train_rows"]),
            "test": int(split_kv["test_rows"]),
            "groups_total": int(split_kv["groups_total"]),
            "groups_train": int(split_kv["groups_train"]),
            "groups_test": int(split_kv["groups_test"]),
            "max_group_size": int(split_kv["max_group_size"]),
            "uncertain_excluded": int(modeling_kv["dropped_uncertain_or_other"])
        },
    }

    merged_ts = df[["id", "sentiment_label"]].merge(
        labeled_timestamps[["id", "createdAt"]],
        on="id",
        how="left",
        validate="one_to_one"
    )
    if merged_ts["createdAt"].isna().any():
        raise ValueError("Missing createdAt for modeled tweets")
    parsed_ts = pd.to_datetime(
        merged_ts["createdAt"], format="%a %b %d %H:%M:%S %z %Y", utc=True
    ).dt.tz_convert("Asia/Jakarta")
    merged_ts["date"] = parsed_ts.dt.strftime("%Y-%m-%d")

    daily_timeline = []
    for date_str, group in merged_ts.groupby("date", sort=True):
        c = counts(group["sentiment_label"])
        daily_timeline.append({
            "date": str(date_str),
            "n": int(len(group)),
            "negative": c["negative"],
            "netral": c["netral"],
            "positive": c["positive"],
            "pct_negative": neg_rate(group)
        })

    return {
        "kpis": kpis,
        "composition": composition,
        "unlisted_batches": unlisted_batches,
        "sampling": sampling,
        "funnel": funnel,
        "pipeline_stages": pipeline_stages,
        "daily_timeline": daily_timeline,
        "method_notes": METHOD_NOTES
    }

def build_sentiment(df: pd.DataFrame) -> dict:
    matrix = []
    for name, batches in QUERY_GROUPS.items():
        group = df[df["source_batch"].isin(batches)]
        matrix.append({
            "group": name,
            "n": int(len(group)),
            "counts": counts(group["sentiment_label"]),
            "share": share(group["sentiment_label"]),
            "pct_needs_review": jnum(group["needs_review"].mean() * 100)
        })

    contrast = []
    for term, pattern in KEYWORDS.items():
        hit = df["text_clean"].str.contains(pattern, regex=True, na=False)
        deltas = []
        for _, group in df.groupby("source_batch", sort=False):
            inside = group["text_clean"].str.contains(pattern, regex=True, na=False)
            if int(inside.sum()) < MIN_SIDE or int((~inside).sum()) < MIN_SIDE:
                continue
            with_neg = 100 * (group.loc[inside, "sentiment_label"] == "negative").mean()
            without_neg = 100 * (group.loc[~inside, "sentiment_label"] == "negative").mean()
            deltas.append(float(with_neg - without_neg))

        contrast.append({
            "term": term,
            "with_n": int(hit.sum()),
            "with_neg": neg_rate(df[hit]),
            "without_n": int((~hit).sum()),
            "without_neg": neg_rate(df[~hit]),
            "delta": jnum(neg_rate(df[hit]) - neg_rate(df[~hit])),
            "batches_compared": len(deltas),
            "delta_min": jnum(min(deltas)) if deltas else 0.0,
            "delta_max": jnum(max(deltas)) if deltas else 0.0
        })

    quality_kv = read_kv_report(ROOT / "data" / "reports" / "quality_report.csv")
    prefix = "reason:needs_review:"
    review_reasons = [
        {"reason": key[len(prefix):], "count": int(val)}
        for key, val in quality_kv.items()
        if key.startswith(prefix)
    ]
    review_reasons.sort(key=lambda r: -r["count"])

    modeling_kv = read_kv_report(ROOT / "data" / "reports" / "modeling_dataset_report.csv")
    imbalance_summary = {
        "uncertain_excluded": int(modeling_kv["dropped_uncertain_or_other"]),
        "modeling": counts(df["sentiment_label"]),
        "train": counts(df[df["split"] == "train"]["sentiment_label"]),
        "test": counts(df[df["split"] == "test"]["sentiment_label"])
    }

    indexed = df.set_index("id")
    sample_tweets = []
    for role, tweet_id in CURATED_SAMPLES:
        if tweet_id not in indexed.index:
            raise ValueError(f"Curated sample id {tweet_id!r} missing from modeling dataset")
        row = indexed.loc[tweet_id]
        sample_tweets.append({
            "role": role,
            "label": str(row["sentiment_label"]),
            "source_batch": str(row["source_batch"]),
            "needs_review": bool(row["needs_review"]),
            "text_clean": str(row["text_clean"])
        })

    return {
        "matrix": matrix,
        "keyword_contrast": contrast,
        "review_reasons": review_reasons,
        "imbalance_summary": imbalance_summary,
        "sample_tweets": sample_tweets
    }

def build_topics(manifest: pd.DataFrame, labeled: pd.Series, modeled: pd.Series) -> dict:
    feats = pd.read_csv(ROOT / "data" / "reports" / "tfidf_top_features.csv")
    parts = feats["feature"].str.split("__", n=1, expand=True)
    feats = feats.assign(kind=parts[0], term=parts[1])
    top = feats[feats["rank"] <= 15]

    best_cfg = json.loads(
        (ROOT / "data" / "reports" / "tfidf_best_config.json").read_text(encoding="utf-8")
    )
    feature_meta = {
        "total_exported": int(len(feats)),
        "word_count": int((feats["kind"] == "word").sum()),
        "char_count": int((feats["kind"] == "char").sum()),
        "top_per_class": 15,
        "model": str(best_cfg["model"]),
        "C": float(best_cfg["C"]),
        "min_df": int(best_cfg["min_df"])
    }

    batch_to_framing = {
        batch: framing
        for framing, batches in QUERY_FRAMING.items()
        for batch in batches
    }

    queries = []
    for row in manifest.itertuples():
        batch_name = str(row.batch)
        if batch_name not in batch_to_framing:
            raise ValueError(f"Unmapped batch in QUERY_FRAMING: {batch_name!r}")
        collected_n = int(row.actual_items)
        labeled_n = int(labeled.get(batch_name, 0))
        modeled_n = int(modeled.get(batch_name, 0))
        queries.append({
            "batch": batch_name,
            "framing": batch_to_framing[batch_name],
            "query": str(row.query),
            "max_items": int(row.max_items),
            "items": collected_n,
            "labeled": labeled_n,
            "modeled": modeled_n,
            "capped": collected_n >= int(row.max_items),
            "yield_pct": jnum(100 * modeled_n / collected_n) if collected_n > 0 else 0.0
        })

    framing_summary = []
    for framing in QUERY_FRAMING:
        rows = [q for q in queries if q["framing"] == framing]
        collected_sum = sum(r["items"] for r in rows)
        labeled_sum = sum(r["labeled"] for r in rows)
        modeled_sum = sum(r["modeled"] for r in rows)
        framing_summary.append({
            "framing": framing,
            "batches": len(rows),
            "collected": collected_sum,
            "labeled": labeled_sum,
            "modeled": modeled_sum,
            "capped_batches": sum(1 for r in rows if r["capped"]),
            "zero_yield_batches": sum(1 for r in rows if r["modeled"] == 0),
            "yield_pct": jnum(100 * modeled_sum / collected_sum) if collected_sum > 0 else 0.0
        })

    return {
        "features": [
            {
                "label": row.label,
                "rank": int(row.rank),
                "term": row.term,
                "kind": row.kind,
                "weight": round(float(row.weight), 4)
            }
            for row in top.itertuples()
        ],
        "feature_meta": feature_meta,
        "queries": queries,
        "framing_summary": framing_summary
    }

def build_evaluation() -> dict:
    cv = pd.read_csv(ROOT / "data" / "results" / "final" / "indobert_cv_results.csv")
    test = json.loads(
        (ROOT / "data" / "results" / "final" / "indobert_test_report.json").read_text(
            encoding="utf-8"
        )
    )
    comparison = json.loads(
        (ROOT / "data" / "results" / "eval" / "comparison_report.json").read_text(
            encoding="utf-8"
        )
    )

    def confusion(path: Path) -> list[list[int]]:
        preds = pd.read_csv(path)
        matrix = confusion_matrix(preds["y_true"], preds["prediction"], labels=LABELS)
        return [[int(v) for v in row] for row in matrix]

    return {
        "cv": {
            "runs": [
                {
                    "seed": int(row.seed),
                    "fold": int(row.fold),
                    "macro_f1": round(float(row.macro_f1), 4),
                    "best_epoch": int(row.best_epoch)
                }
                for row in cv.itertuples()
            ],
            "mean": round(float(cv["macro_f1"].mean()), 4),
            "std": round(float(cv["macro_f1"].std()), 4),
            "min": round(float(cv["macro_f1"].min()), 4),
            "max": round(float(cv["macro_f1"].max()), 4),
            "n_runs": int(len(cv))
        },
        "confusion": {
            "tfidf": confusion(ROOT / "data" / "reports" / "preds_tfidf.csv"),
            "indobert": confusion(
                ROOT / "data" / "results" / "final" / "preds_indobert.csv"
            ),
        },
        "test": test,
        "comparison": comparison
    }

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    if df["needs_review"].dtype != bool:
        raise ValueError(f"needs_review must be bool, got {df['needs_review'].dtype}")

    manifest = pd.read_csv(
        ROOT / "data" / "raw" / "metadata" / "scraping_manifest.csv",
        dtype={"batch": "string", "query": "string"},
    )

    labeled = load_labeled_timestamps()

    overview = build_overview(
        df,
        manifest,
        date_span(labeled),
        labeled["source_batch"].value_counts(),
        df["source_batch"].value_counts(),
        labeled,
    )
    assert overview["funnel"] == {"collected": 2473, "labeled": 1305, "modeled": 1069}, overview["funnel"]
    assert sum(1 for s in overview["sampling"] if s["modeled"] == 0) == 4
    assert overview["unlisted_batches"]["n"] == 269, overview["unlisted_batches"]
    assert sum(d["n"] for d in overview["daily_timeline"]) == 1069
    assert overview["pipeline_stages"]["split"]["groups_total"] == 935

    sentiment = build_sentiment(df)
    assert sentiment["imbalance_summary"]["uncertain_excluded"] == 229
    assert len(sentiment["sample_tweets"]) == 4

    topics = build_topics(
        manifest,
        labeled["source_batch"].value_counts(),
        df["source_batch"].value_counts(),
    )
    assert len(topics["features"]) == 45
    assert topics["feature_meta"]["word_count"] == 60 and topics["feature_meta"]["char_count"] == 0
    assert len(topics["queries"]) == 23
    assert sum(row["modeled"] for row in topics["framing_summary"]) == 1069
    assert sum(row["collected"] for row in topics["framing_summary"]) == 2473

    evaluation = build_evaluation()

    composition = overview["composition"]
    assert [c["n"] for c in composition] == [118, 108, 206, 248, 80, 40], [
        c["n"] for c in composition
    ]
    assert [c["neg"] for c in composition] == [90.7, 88.0, 86.4, 76.6, 67.5, 27.5], [
        c["neg"] for c in composition
    ]
    assert sum(c["n"] for c in composition) == 800
    assert composition[2]["n_confident"] == 32
    assert overview["kpis"]["tweets"] == 1069
    assert overview["kpis"]["batches"] == 19
    assert overview["kpis"]["needs_review"] == 299
    assert sum(1 for s in overview["sampling"] if s["capped"]) == 2

    by_term = {row["term"]: row for row in sentiment["keyword_contrast"]}
    assert list(by_term) == ["tone deaf", "maaf", "privilege", "mindfulness"], list(by_term)
    assert [by_term[t]["with_n"] for t in by_term] == [278, 96, 158, 580]
    assert [by_term[t]["delta"] for t in by_term] == [4.5, -26.6, -5.0, -2.9]
    assert [by_term[t]["batches_compared"] for t in by_term] == [9, 5, 6, 3]

    # the panel claims keyword presence does not explain the negativity
    # if that ever stops being true, fail here instead of shipping a false caption
    for term, row in by_term.items():
        assert row["delta_min"] < 0 < row["delta_max"], (term, row)
    for term in ["tone deaf", "privilege", "mindfulness"]:
        assert abs(by_term[term]["delta"]) <= 5.0, (term, by_term[term]["delta"])

    assert evaluation["cv"]["n_runs"] == 15
    assert sum(map(sum, evaluation["confusion"]["indobert"])) == 213

    write_json("overview", overview)
    write_json("sentiment", sentiment)
    write_json("topics", topics)
    write_json("evaluation", evaluation)

    print("ok:", overview["kpis"]["date_range"])

if __name__ == "__main__":
    main()