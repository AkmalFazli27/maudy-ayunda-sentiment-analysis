from __future__ import annotations
import json, re, sys
import pandas as pd
import math
from pathlib import Path
from modeling.common import load_dataset, get_train_test
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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

KEYWORDS = {
    "tone deaf": r"tone\s*deaf",
    "minta maaf": r"maaf",
    "napak tanah": r"napak\s*tanah",
    "privilege": r"privilege|privilese|hak istimewa",
    "mindfulness": r"mindfulness",
    "elit": r"\belit",
}

METHOD_NOTES = [
    "1,069 tweets were collected through 23 keyword queries aimed at controversy vocabulary.",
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

def date_span() -> str:
    lab = pd.read_csv(
        ROOT / "data" / "interim" / "final_labeled.csv",
        dtype={"id": "string"},
        usecols=["id", "createdAt"],
    )
    ts = pd.to_datetime(lab["createdAt"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    dates = ts.dt.tz_convert("Asia/Jakarta").dt.date
    lo, hi = dates.min(), dates.max()
    if (lo.year, lo.month) == (hi.year, hi.month):
        return f"{lo:%d}\u2013{hi:%d %b %Y}"
    return f"{lo:%d %b %Y} \u2013 {hi:%d %b %Y}"

def build_overview(df: pd.DataFrame, manifest: pd.DataFrame, span: str) -> dict:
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

    kpis = {
        "tweets": int(len(df)),
        "queries": int(len(manifest)),
        "pct_negative": neg_rate(df),
        "needs_review": int(df["needs_review"].sum()),
        "date_range": span
    }

    sampling = [
        {
            "batch": row.batch,
            "query": row.query,
            "max_items": int(row.max_items),
            "actual_items": int(row.actual_items),
            "capped": int(row.actual_items) >= int(row.max_items)
        }
        for row in manifest.itertuples()
    ]

    return {
        "kpis": kpis,
        "composition": composition,
        "sampling": sampling,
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
        contrast.append({
            "term": term,
            "with_n": int(hit.sum()),
            "with_neg": neg_rate(df[hit]),
            "without_n": int((~hit).sum()),
            "without_neg": neg_rate(df[~hit])
        })

    return {"matrix": matrix, "keyword_contrast": contrast}

def build_topics(manifest: pd.DataFrame) -> dict:
    feats = pd.read_csv(ROOT / "data" / "reports" / "tfidf_top_features.csv")
    parts = feats["feature"].str.split("__", n=1, expand=True)
    feats = feats.assign(kind=parts[0], term=parts[1])
    top = feats[feats["rank"] <= 12]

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
        "queries": [
            {"batch": row.batch, "query": row.query, "items": int(row.actual_items)}
            for row in manifest.itertuples()
        ]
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

    overview = build_overview(df, manifest, date_span())
    sentiment = build_sentiment(df)
    topics = build_topics(manifest)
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
    assert overview["kpis"]["needs_review"] == 299
    assert sum(1 for s in overview["sampling"] if s["capped"]) == 2
    assert evaluation["cv"]["n_runs"] == 15
    assert sum(map(sum, evaluation["confusion"]["indobert"])) == 213

    write_json("overview", overview)
    write_json("sentiment", sentiment)
    write_json("topics", topics)
    write_json("evaluation", evaluation)

    print("ok:", overview["kpis"]["date_range"])

if __name__ == "__main__":
    main()