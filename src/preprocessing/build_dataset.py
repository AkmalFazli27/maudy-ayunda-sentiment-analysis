from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "final_labeled.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "modeling.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "modeling_dataset_report.csv"
CORE_CONFLICT_PATH = PROJECT_ROOT / "data" / "reports" / "core_dup_conflicts.csv"
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string"
}

MODEL_LABELS = ["negative", "netral", "positive"]
KEEP_COLUMNS = [
    "id", "core", "sentiment_label", "lang",
    "source_batch", "batch_id", "conversationId", "needs_review"
]
REQUIRED_COLUMNS = {
    "id", "core", "sentiment_label", "lang", "source_batch", "batch_id",
    "conversationId", "qc_status", "is_text_duplicate", "text_duplicate_group"
}

def load_labeled(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input does not exist: {path}")
    frame = pd.read_csv(path, dtype=ID_DTYPES, encoding="utf-8", low_memory=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    return frame

def filter_labels(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["sentiment_label"] = out["sentiment_label"].astype(str).str.strip().str.lower()
    return out[out["sentiment_label"].isin(MODEL_LABELS)].copy()

def add_review_flag(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["needs_review"] = out["qc_status"].eq("NEEDS_REVIEW")
    return out

def remove_text_duplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    is_dup = frame["is_text_duplicate"].astype(str).str.lower().isin(["true", "1", "t"])
    grouped = frame[is_dup]

    conflicts = grouped.groupby("text_duplicate_group")["sentiment_label"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Duplicate group has conflicting labels; resolve manually")

    drop_mask = is_dup & frame.duplicated(subset="text_duplicate_group", keep="first")
    return frame[~drop_mask].copy(), int(drop_mask.sum())

def remove_core_duplicates(frame: pd.DataFrame):
    out = frame.copy()
    out["core_key"] = out["core"].astype(str).str.strip().str.lower()

    label_counts = out.groupby("core_key")["sentiment_label"].nunique()
    conflict_keys = set(label_counts[label_counts > 1].index)
    conflicts = out[out["core_key"].isin(conflict_keys)].copy()
    consistent = out[~out["core_key"].isin(conflict_keys)].copy()
    kept = (consistent.sort_values("id", kind="mergesort").drop_duplicates("core_key", keep="first"))

    dropped_consistent = len(consistent) - len(kept)
    dropped_conflict = len(conflicts)
    return (
        kept.drop(columns=["core_key"]),
        dropped_consistent,
        dropped_conflict,
        conflicts,
    )

def finalize(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[KEEP_COLUMNS].copy()
    out["core"] = out["core"].astype(str).str.strip()
    out = out[out["core"].ne("")]
    if not out["id"].is_unique:
        raise ValueError("Duplicates ids in modeling set")
    return out.sort_values("id").reset_index(drop=True)

def write_outputs(frame: pd.DataFrame, dropped: dict) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    counts = frame["sentiment_label"].value_counts()
    rows = [("run_at", datetime.now(timezone.utc).isoformat()), ("rows_out", len(frame))]
    rows += [(f"dropped_{k}", v) for k, v in dropped.items()]
    rows += [(f"class_{k}", v) for k, v in counts.items()]
    rows.append(("needs_review_rows", int(frame["needs_review"].sum())))
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(REPORT_PATH, index=False)
    print(counts.to_string())

def main() -> None:
    raw = load_labeled(INPUT_PATH)
    labeled = filter_labels(raw)
    dropped = {"uncertain_or_other": len(raw) - len(labeled)}
    labeled = add_review_flag(labeled)
    labeled, n_text_dup = remove_text_duplicate(labeled)
    dropped["text_duplicate"] = n_text_dup
    labeled, n_core_dup, n_core_conflict, core_conflicts = remove_core_duplicates(labeled)
    dropped["core_duplicate_consistent"] = n_core_dup
    dropped["core_duplicate_conflict"] = n_core_conflict
    CORE_CONFLICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    core_conflicts.to_csv(CORE_CONFLICT_PATH, index=False, encoding="utf-8")
    write_outputs(finalize(labeled), dropped)

if __name__ == "__main__":
    main()