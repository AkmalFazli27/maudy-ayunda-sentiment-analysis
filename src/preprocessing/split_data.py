from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "modeling.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "split_report.csv"

SEED = 42
TEST_FOLDS = 5
CV_FOLDS = 5
TEST_RATIO_MIN = 0.18
TEST_RATIO_MAX = 0.22
MIN_TEST_POSITIVE = 10

EXPECTED_LABELS = {"negative", "netral", "positive"}
REQUIRED_COLUMNS = [
    "id",
    "core",
    "sentiment_label",
    "lang",
    "source_batch",
    "batch_id",
    "conversationId",
    "needs_review",
]
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
}

def load_modeling_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input doesn't exist: {path}")

    df = pd.read_csv(path, dtype=ID_DTYPES, encoding="utf-8", low_memory=False)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Important column doesn't exist: {sorted(missing)}")

    df = df[REQUIRED_COLUMNS].copy()

    df["id"] = df["id"].astype("string").str.strip()
    df["conversationId"] = df["conversationId"].astype("string").str.strip()
    df["core"] = df["core"].astype("string").str.strip()
    df["sentiment_label"] = (df["sentiment_label"].astype("string").str.strip().str.lower())
    df["lang"] = df["lang"].astype("string").str.strip().str.lower()
    df["source_batch"] = df["source_batch"].astype("string").str.strip()
    df["needs_review"] = (
        df["needs_review"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )

    if df["id"].isna().any() or df["id"].eq("").any():
        raise ValueError("id cannot be empty")
    if df["conversationId"].isna().any() or df["conversationId"].eq("").any():
        raise ValueError("conversationId cannot be empty")
    if df["core"].isna().any() or df["core"].eq("").any():
        raise ValueError("core cannot be empty")
    if df["needs_review"].isna().any():
        raise ValueError("needs_review must be a True/False")
    if df["lang"].isna().any() or df["lang"].eq("").any():
        raise ValueError("lang cannot be empty")
    if df["source_batch"].isna().any() or df["source_batch"].eq("").any():
        raise ValueError("source_batch cannot be empty")
    if df["batch_id"].isna().any():
        raise ValueError("batch_id cannot be empty")
    if df["sentiment_label"].isna().any():
        raise ValueError("sentiment_label cannot be empty")

    invalid_labels = set(df["sentiment_label"]) - EXPECTED_LABELS
    if invalid_labels:
        raise ValueError(
            f"Unknown label: {sorted(invalid_labels)}. "
            "Rerun build_dataset.py first"
        )

    if df["id"].duplicated().any():
        raise ValueError("Duplicate id found")

    core_key = df["core"].astype("string").str.lower()
    if core_key.duplicated().any():
        raise ValueError(
            "Duplicate core found. Rerun build_dataset.py first"
        )

    if not df["id"].str.fullmatch(r"\d+").all():
        raise ValueError("id must be a string of numbers")

    return df.sort_values("id", kind="mergesort").reset_index(drop=True)
