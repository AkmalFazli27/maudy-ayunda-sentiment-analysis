from datetime import datetime, timezone
from pathlib import Path
import re

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "deduplicated.csv"
SCORED_PATH = PROJECT_ROOT / "data" / "interim" / "qc_scored.csv"
KEEP_PATH = PROJECT_ROOT / "data" / "interim" / "keep_for_labeling.csv"
REVIEW_PATH = PROJECT_ROOT / "data" / "interim" / "needs_review.csv"
EXCLUDED_PATH = PROJECT_ROOT / "data" / "interim" / "excluded.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "quality_report.csv"

KEEP_LANGS = {"in", "en"}
SHORT_THRESHOLD = 40  # text_norm < 40 -> NEEDS_REVIEW

MAUDY_PATTERN = r"maudy|ayunda"
ISSUE_PATTERN = (
    r"mindfulness|tone.?deaf|privilege|priviledge|privilese|"
    r"napak tanah|nirempati|nir empati|tidak berempati|kurang empati|"
    r"minta maaf|klarifikasi|permintaan maaf|tidak peka|kurang peka|"
    r"tidak sensitif|kurang sensitif|tidak empati|elit|elite|orang kaya|"
    r"kalangan atas|membumi|buku mahal|baca buku|beli buku|minat baca|"
    r"literasi|bad news|berita buruk|berita|buruk"
)
SPAM_PROMO_PATTERN = r"slot|gacor|maxwin|togel|judi|open BO|promo|diskon"

URL_RE = re.compile(r"http\S+")
MENTION_RE = re.compile(r"@\w+")

def core_text(s: str) -> str:
    s = URL_RE.sub("", str(s))
    s = MENTION_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load() -> pd.DataFrame:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"There's no input: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH, dtype={"id": "string"}, low_memory=False, encoding="utf-8")
    if "text_norm" not in df.columns or "lang" not in df.columns:
        raise ValueError("The text_norm/lang column is missing from deduplicated.csv")
    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text_len"] = out["text"].astype(str).str.len()
    out["text_norm_len"] = out["text_norm"].astype(str).str.len()

    out.loc[out["text_norm"].isna(), "text_norm_len"] = -1
    norm = out["text_norm"].fillna("")
    out["has_maudy"] = norm.str.contains(MAUDY_PATTERN, case=False, regex=True)
    out["has_issue_kw"] = norm.str.contains(ISSUE_PATTERN, case=False, regex=True)
    out["core"] = out["text_norm"].fillna("").map(core_text)
    out["core_len"] = out["core"].str.len()
    out["has_spam_promo"] = norm.str.contains(SPAM_PROMO_PATTERN, case=False, regex=True)
    out["has_url"] = out["text"].astype(str).str.contains(r"http\S+|t\.co/", regex=True)
    created = pd.to_datetime(
        out["createdAt"], format="%a %b %d %H:%M:%S %z %Y",
        errors="coerce", utc=True
    )
    out["created_invalid"] = created.isna()
    return out