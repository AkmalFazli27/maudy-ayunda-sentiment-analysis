from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = PROJECT_ROOT / "data" / "raw" / "batches"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MERGED_OUTPUT_PATH = INTERIM_DIR / "merged_data.csv"
REPORT_OUTPUT_PATH = PROJECT_ROOT / "data" / "reports" / "merge_report.json"

REQUIRED_COLUMNS = {
    "type",
    "id",
    "url",
    "text",
    "createdAt",
    "lang",
    "isReply",
    "inReplyToId",
    "conversationId",
    "retweetCount",
    "replyCount",
    "likeCount",
    "quoteCount",
    "viewCount",
    "source_batch",
}

def discover_batch_files(batch_dir: Path) -> list[Path]:
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"Batch folder not found: {batch_dir}")

    files = sorted(batch_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"There is no CSV in: {batch_dir}")

    return files

def validate_required_columns(frame: pd.DataFrame, input_path: Path) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            f"Batch '{input_path.name}' is missing a required column: {sorted(missing)}"
        )