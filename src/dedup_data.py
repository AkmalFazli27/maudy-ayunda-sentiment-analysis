from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "merged_data.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "interim" / "deduplicated.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "dedup_report.csv"

REQUIRED_COLUMNS = {"id", "text", "source_batch", "merge_source_file", "createdAt"}

def load_merged(input_path: Path) -> pd.DataFrame:
    if not input_path.is_file():
        raise FileNotFoundError(f"Merge file does not exist: {input_path}")
    frame = pd.read_csv(input_path, encoding="utf-8", low_memory=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Required field is missing: {sorted(missing)}")
    return frame

def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["id_str"] = out["id"].astype(str).str.strip()
    out["created_parse"] = pd.DataFrame(out["created_at"], errors="coerce", utc=True)
    out["source_batch"] = out["source_batch"].astype(str).str.strip()
    out["merged_source_file"] = out["merge_source_file"].astype(str).str.strip()
    return out

def build_text_norm(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.lower()
    s = s.str.replace(r"http\S+", "", regex=True)
    s = s.str.replace(r"@\w+", "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s
