from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BATCH_DIR = PROJECT_ROOT / "data" / "raw" / "batches"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MERGED_OUTPUT_PATH = INTERIM_DIR / "merged_data.csv"
REPORT_OUTPUT_PATH = PROJECT_ROOT / "data" / "reports" / "merge_report.csv"
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string",
}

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
    frame = pd.read_csv(path, encoding="utf-8", low_memory=False, dtype=ID_DTYPES)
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

def merge_batches(
        batch_dir: Path = BATCH_DIR, 
        output_path: Path = MERGED_OUTPUT_PATH, 
        report_path: Path = REPORT_OUTPUT_PATH
        ) -> pd.DataFrame: 

    files = discover_batch_files(batch_dir)
    frames = []
    reports = []
    for path in files:
        frame, report = read_batch(path)
        frames.append(frame)
        reports.append(report)

    merged = pd.concat(frames, ignore_index=True, sort=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False, encoding="utf-8")
    pd.DataFrame(reports).to_csv(report_path, index=False, encoding="utf-8")

    print(f"Batch {len(files)} found")
    print(f"Total rows after merge: {len(merged)}")
    print(f"Output: {output_path}")
    print(f"Report: {report_path}")

    return merged

def main() -> int:
    merge_batches()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
