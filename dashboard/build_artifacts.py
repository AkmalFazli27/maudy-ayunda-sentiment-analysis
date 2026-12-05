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
from sklearn.metrics import confusion_matrix, f1_score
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

CURATED_DISAGREEMENTS = [
    ("indobert_only", "2100585697606553987"),
    ("indobert_only", "2100144076159099115"),
    ("tfidf_only", "2099397858760036560"),
    ("tfidf_only", "2100149872355844441"),
    ("both_wrong", "2099298081057714360"),
    ("both_wrong", "2099695065597911083"),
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

def build_evaluation(df: pd.DataFrame) -> dict:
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
        preds = pd.read_csv(path, dtype={"id": "string"})
        matrix = confusion_matrix(preds["y_true"], preds["prediction"], labels=LABELS)
        return [[int(v) for v in row] for row in matrix]

    split_kv = read_kv_report(ROOT / "data" / "reports" / "split_report.csv")
    protocol = {
        "train_rows": int(split_kv["train_rows"]),
        "test_rows": int(split_kv["test_rows"]),
        "groups_total": int(split_kv["groups_total"]),
        "groups_train": int(split_kv["groups_train"]),
        "groups_test": int(split_kv["groups_test"]),
        "max_group_size": int(split_kv["max_group_size"]),
        "train_counts": counts(df[df["split"] == "train"]["sentiment_label"]),
        "test_counts": counts(df[df["split"] == "test"]["sentiment_label"]),
    }

    tfidf_cv_df = pd.read_csv(ROOT / "data" / "reports" / "tfidf_cv_summary.csv")
    tfidf_cv = [
        {
            "model": str(row.model),
            "C": float(row.C),
            "min_df": int(row.min_df),
            "macro_f1_mean": round(float(row.macro_f1_mean), 4),
            "macro_f1_std": round(float(row.macro_f1_std), 4),
            "macro_f1_min": round(float(row.macro_f1_min), 4),
            "macro_f1_max": round(float(row.macro_f1_max), 4),
            "n_folds": int(row.n_folds),
        }
        for row in tfidf_cv_df.itertuples()
    ]
    tfidf_test = json.loads(
        (ROOT / "data" / "reports" / "tfidf_test_report.json").read_text(encoding="utf-8")
    )

    indobert_sweep = []
    for run_id in ("lr2e5", "lr5e5", "final"):
        summary_row = pd.read_csv(
            ROOT / "data" / "results" / run_id / "indobert_cv_summary.csv"
        ).iloc[0]
        indobert_sweep.append({
            "run_id": run_id,
            "lr": float(summary_row["lr"]),
            "macro_f1_mean": round(float(summary_row["macro_f1_mean"]), 4),
            "macro_f1_std": round(float(summary_row["macro_f1_std"]), 4),
            "macro_f1_min": round(float(summary_row["macro_f1_min"]), 4),
            "macro_f1_max": round(float(summary_row["macro_f1_max"]), 4),
            "n_runs": int(summary_row["n_runs"]),
        })

    log_df = pd.read_csv(ROOT / "data" / "results" / "final" / "indobert_train_log.csv")
    epochs_summary = []
    for epoch_num, group in log_df.groupby("epoch", sort=True):
        epochs_summary.append({
            "epoch": int(epoch_num),
            "train_loss_mean": round(float(group["train_loss"].mean()), 4),
            "train_loss_std": round(float(group["train_loss"].std()), 4),
            "val_macro_f1_mean": round(float(group["val_macro_f1"].mean()), 4),
            "val_macro_f1_std": round(float(group["val_macro_f1"].std()), 4),
        })
    train_curve = {
        "epochs": epochs_summary,
        "best_epoch_counts": [
            {"epoch": e, "count": int((cv["best_epoch"] == e).sum())}
            for e in (1, 2, 3, 4)
        ],
        "median_best_epoch": int(cv["best_epoch"].median()),
    }

    def eval_f1(path: Path) -> dict:
        preds = pd.read_csv(path, dtype={"id": "string"})
        scores = f1_score(
            preds["y_true"], preds["prediction"], labels=LABELS, average=None, zero_division=0
        )
        return {
            "n": int(len(preds)),
            "macro_f1": round(float(scores.mean()), 4),
            "negative": round(float(scores[0]), 4),
            "netral": round(float(scores[1]), 4),
            "positive": round(float(scores[2]), 4),
        }

    oof_vs_test = {
        "tfidf": {
            "oof": eval_f1(ROOT / "data" / "reports" / "tfidf_oof_predictions.csv"),
            "test": eval_f1(ROOT / "data" / "reports" / "preds_tfidf.csv"),
        },
        "indobert": {
            "oof": eval_f1(ROOT / "data" / "results" / "final" / "indobert_oof_predictions.csv"),
            "test": eval_f1(ROOT / "data" / "results" / "final" / "preds_indobert.csv"),
        },
    }

    preds_tfidf = pd.read_csv(
        ROOT / "data" / "reports" / "preds_tfidf.csv", dtype={"id": "string"}
    ).rename(columns={"prediction": "pred_tfidf"})
    preds_indobert = pd.read_csv(
        ROOT / "data" / "results" / "final" / "preds_indobert.csv", dtype={"id": "string"}
    ).rename(columns={"prediction": "pred_indobert"})
    merged_eval = (
        preds_tfidf
        .merge(preds_indobert, on=["id", "y_true"], how="inner", validate="one_to_one")
        .merge(
            df[["id", "needs_review", "source_batch", "text_clean"]],
            on="id",
            how="inner",
            validate="one_to_one",
        )
    )
    if len(merged_eval) != 213:
        raise ValueError(f"Expected 213 merged test predictions, got {len(merged_eval)}")

    ok_t = merged_eval["pred_tfidf"] == merged_eval["y_true"]
    ok_i = merged_eval["pred_indobert"] == merged_eval["y_true"]
    agreement = {
        "both_ok": int((ok_t & ok_i).sum()),
        "tfidf_only": int((ok_t & ~ok_i).sum()),
        "indobert_only": int((~ok_t & ok_i).sum()),
        "both_wrong": int((~ok_t & ~ok_i).sum()),
    }

    by_review = []
    for nr in (False, True):
        sub = merged_eval[merged_eval["needs_review"] == nr]
        ft = float(
            f1_score(sub["y_true"], sub["pred_tfidf"], labels=LABELS, average="macro", zero_division=0)
        )
        fi = float(
            f1_score(sub["y_true"], sub["pred_indobert"], labels=LABELS, average="macro", zero_division=0)
        )
        by_review.append({
            "needs_review": nr,
            "n": int(len(sub)),
            "tfidf_macro_f1": round(ft, 4),
            "indobert_macro_f1": round(fi, 4),
            "delta_macro_f1": round(fi - ft, 4),
            "tfidf_acc": round(float((sub["pred_tfidf"] == sub["y_true"]).mean()), 4),
            "indobert_acc": round(float((sub["pred_indobert"] == sub["y_true"]).mean()), 4),
        })

    indexed_eval = merged_eval.set_index("id")
    disagreement_samples = []
    for expected_bucket, tweet_id in CURATED_DISAGREEMENTS:
        if tweet_id not in indexed_eval.index:
            raise ValueError(f"Disagreement sample {tweet_id!r} missing from test predictions")
        row = indexed_eval.loc[tweet_id]
        t_right = row["pred_tfidf"] == row["y_true"]
        i_right = row["pred_indobert"] == row["y_true"]
        if not t_right and i_right:
            actual_bucket = "indobert_only"
        elif t_right and not i_right:
            actual_bucket = "tfidf_only"
        elif not t_right and not i_right:
            actual_bucket = "both_wrong"
        else:
            actual_bucket = "both_ok"
        if actual_bucket != expected_bucket:
            raise ValueError(
                f"Sample {tweet_id!r} expected {expected_bucket!r}, got {actual_bucket!r}"
            )
        disagreement_samples.append({
            "bucket": expected_bucket,
            "y_true": str(row["y_true"]),
            "pred_tfidf": str(row["pred_tfidf"]),
            "pred_indobert": str(row["pred_indobert"]),
            "needs_review": bool(row["needs_review"]),
            "source_batch": str(row["source_batch"]),
            "text_clean": str(row["text_clean"]),
        })

    prov_path = ROOT / "data" / "results" / "demo_model" / "provenance.json"
    if prov_path.is_file():
        prov_raw = json.loads(prov_path.read_text(encoding="utf-8"))
        recipe = prov_raw.get("recipe", {})
        demo_provenance = {
            "base": str(recipe.get("base", "indolem/indobertweet-base-uncased")),
            "lr": float(recipe.get("lr", 5e-05)),
            "final_epochs": int(recipe.get("final_epochs", 3)),
            "max_len": int(recipe.get("max_len", 256)),
            "batch_size": int(recipe.get("batch_size", 16)),
            "seed": int(recipe.get("seed", 42)),
            "train_rows": int(prov_raw.get("train_rows", 856)),
            "note": str(prov_raw.get(
                "note",
                "Re-fit of the selected configuration on all train rows. NOT the checkpoint behind the reported test macro-F1 0.6116.",
            )),
        }
    else:
        demo_provenance = {
            "base": "indolem/indobertweet-base-uncased",
            "lr": 5e-05,
            "final_epochs": 3,
            "max_len": 256,
            "batch_size": 16,
            "seed": 42,
            "train_rows": 856,
            "note": "Re-fit of the selected configuration on all train rows. NOT the checkpoint behind the reported test macro-F1 0.6116.",
        }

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
        "comparison": comparison,
        "protocol": protocol,
        "tfidf_cv": tfidf_cv,
        "tfidf_test": tfidf_test,
        "indobert_sweep": indobert_sweep,
        "train_curve": train_curve,
        "oof_vs_test": oof_vs_test,
        "error_analysis": {
            "agreement": agreement,
            "by_review": by_review,
            "disagreement_samples": disagreement_samples,
        },
        "demo_provenance": demo_provenance,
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

    evaluation = build_evaluation(df)
    assert len(evaluation["tfidf_cv"]) == 12
    assert len(evaluation["indobert_sweep"]) == 3
    assert len(evaluation["train_curve"]["epochs"]) == 4
    assert evaluation["train_curve"]["median_best_epoch"] == 3
    assert evaluation["error_analysis"]["agreement"] == {
        "both_ok": 163,
        "tfidf_only": 16,
        "indobert_only": 9,
        "both_wrong": 25,
    }
    assert len(evaluation["error_analysis"]["disagreement_samples"]) == 6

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