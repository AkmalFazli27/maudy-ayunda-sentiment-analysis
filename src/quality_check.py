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