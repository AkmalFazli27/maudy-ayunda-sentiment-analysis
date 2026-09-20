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

def read_batch(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path, encoding="utf-8", low_memory=False)
    validate_required_columns(frame, path)

    empty_text = frame["text"].isna() | (frame["text"].astype(str).str.strip() == "")
    empty_id = frame["id"].isna() | (frame["id"].astype(str).str.strip() == "")

    report = {
        "source_batch": frame["source_batch"].iloc[0] if len(frame) > 0 else path.stem,
        "input_file": path.name,
        "row_count": len(frame),
        "required_columns_valid": True,
        "empty_text_count": int(empty_text.sum()),
        "empty_id_count": int(empty_id.sum()),
        "duplicate_id_count_within_batch": int(frame.duplicated(subset=["id"]).sum())
    }

    frame = frame.copy()
    frame["merge_source_file"] = path.name
    frame["merge_run_at"]= datetime.now(timezone.utc).isoformat()

    return frame, report

