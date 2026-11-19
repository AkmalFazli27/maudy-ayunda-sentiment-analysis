from __future__ import annotations
import json, re, sys
import pandas as pd
import math
from pathlib import Path
from modeling.common import load_dataset, get_train_test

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