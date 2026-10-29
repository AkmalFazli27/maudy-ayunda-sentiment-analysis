from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "final_labeled.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "modeling.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "modeling_dataset_report.csv"
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string",
}

MODEL_LABELS = ["negative", "netral", "positive"]
KEEP_COLUMNS = [
    "id", "core", "sentiment_label", "lang",
    "source_batch", "batch_id", "conversationId", "needs_review",
]
REQUIRED_COLUMNS = {
    "id", "core", "sentiment_label", "lang", "source_batch", "batch_id",
    "conversationId", "qc_status", "is_text_duplicate", "text_duplicate_group",
}

def load_labeled(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input does not exist: {path}")
    frame = pd.read_csv(path, dtype=ID_DTYPES, encoding="utf-8", low_memory=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    return frame
