from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "final_labeled.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "modeling.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "modeling_dataset_report.csv"

MODEL_LABELS = ["negative", "netral", "positive"]
KEEP_COLUMNS = [
    "id", "core", "sentiment_label", "lang",
    "source_batch", "batch_id", "conversationId", "needs_review",
]
REQUIRED_COLUMNS = {
    "id", "core", "sentiment_label", "lang", "source_batch", "batch_id",
    "conversationId", "qc_status", "is_text_duplicate", "text_duplicate_group",
}