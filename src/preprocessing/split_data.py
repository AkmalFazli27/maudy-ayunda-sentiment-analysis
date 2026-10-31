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

def build_leakge_group(df: pd.DataFrame) -> pd.Series:
    # combine row with the same conversationId and same core text
    if df.index.tolist() != list(range(len(df))):
        raise ValueError("build_leakage_group expects a 0..n-1 index")

    frame = df.copy()
    frame["core_key"] = frame["core"].astype("string").str.strip().str.lower()
    n = len(frame)
    parent = list(len(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, idx in frame.groupby("conversationId", sort=False).groups.items():
        idx = list(idx)
        for j in idx[1:]:
            union(idx[0], j)

    for _, idx in frame.groupby("core_key", sort=False).groups.items():
        idx = list(idx)
        for j in idx[1:]:
            union(idx[0], j)

    root_min: dict[int, int] = {}
    for i in range(n):
        root = find(i)
        value = int(frame.at[i, "id"])
        root_min[root] = min(root_min.get(root, value), value)

    return pd.Series(
        [str(root_min[find(i)]) for i in range(n)],
        index=frame.index,
        name="group_id",
        dtype="string",
    )

def assign_test_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sgkf = StratifiedGroupKFold(
        n_splits=TEST_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    train_idx, test_idx = next(
        sgkf.split(
            df[["id"]],
            df["sentiment_label"],
            df["group_id"]
        )
    )

    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    return train, test

def assign_cv_folds(df: pd.DataFrame) -> pd.DataFrame:
    train = train.reset_index(drop=True).copy()
    fold = pd.Series(-1, index=train.index, dtype="int64")

    sgkf = StratifiedGroupKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    for fold_id, (_, val_idx) in enumerate(
        sgkf.split(
            train[["id"]],
            train["sentiment_label"],
            train["group_id"],
        )
    ):fold.iloc[val_idx] = fold_id

    if (fold < 0).any():
        raise ValueError("There is a row train that hasn't yet been folded")

    train["fold"] = fold
    return train

def build_splits_table(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    train_part = train_df[["id", "group_id", "fold"]].assign(split="train")
    test_part = test_df[["id", "group_id"]].assign(split="test", fold=-1)

    splits = pd.concat([train_part, test_part], ignore_index=True)
    splits = splits[["id", "split", "fold", "group_id"]]
    return splits.sort_values("id", kind="mergesort").reset_index(drop=True)

