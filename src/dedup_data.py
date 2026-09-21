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