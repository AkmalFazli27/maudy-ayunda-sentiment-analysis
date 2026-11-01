from __future__ import annotations
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "modeling.csv"
SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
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

def build_leakage_groups(df: pd.DataFrame) -> pd.Series:
    # combine row with the same conversationId and same core text
    if df.index.tolist() != list(range(len(df))):
        raise ValueError("build_leakage_group expects a 0..n-1 index")

    frame = df.copy()
    frame["core_key"] = frame["core"].astype("string").str.strip().str.lower()
    n = len(frame)
    parent = list(range(n))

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
    train = df.reset_index(drop=True).copy()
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
    ):
        fold.iloc[val_idx] = fold_id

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

def validate_splits(full_df: pd.DataFrame, splits: pd.DataFrame) -> None:
    required = {"id", "split", "fold", "group_id"}
    missing = required - set(splits.columns)
    if missing:
        raise ValueError(f"The splits column is incomplete: {sorted(missing)}")

    if splits["id"].duplicated().any():
        raise ValueError("duplicate id in splits")
    if len(splits) != len(full_df):
        raise ValueError("The number of row splits doesn't match the modeling.")
    if set(splits["id"]) != set(full_df["id"]):
        raise ValueError("id splits and modeling are not the same.")
    if set(splits["split"]) != {"train", "test"}:
        raise ValueError("split must contain train and test")
    if splits["group_id"].isna().any():
        raise ValueError("group_id can't be empty")

    merged = splits.merge(
        full_df[
            [
                "id",
                "conversationId",
                "core",
                "sentiment_label",
                "needs_review",
                "lang",
                "source_batch",
            ]
        ],
        on="id",
        how="left",
        validate="one_to_one"
    )

    merged["core_key"] = (merged["core"].astype("string").str.strip().str.lower())

    if merged[["conversationId", "core", "sentiment_label"]].isna().any().any():
        raise ValueError("There are row splits that lack metadata modeling")

    train = merged[merged["split"] == "train"]
    test = merged[merged["split"] == "test"]

    if set(train["id"]) & set(test["id"]):
        raise ValueError("The id appears in both the train and test sets")

    if set(train["group_id"]) & set(test["group_id"]):
        raise ValueError("group leakage: The group_id appears in both the train and test sets")

    if set(train["conversationId"]) & set(test["conversationId"]):
        raise ValueError("conversation leakage: The conversationId appears in both the train and test sets")

    if set(train["core_key"]) & set(test["core_key"]):
        raise ValueError("text leakage: The core appears in both the train and test sets")

    if not train["fold"].between(0, CV_FOLDS - 1).all():
        raise ValueError("fold train must be 0..4")

    if not (test["fold"] == -1).all():
        raise ValueError("fold test must be -1")

    if set(train["fold"]) != set(range(CV_FOLDS)):
        raise ValueError("not all CV fold are filled")

    for fold_id in range(CV_FOLDS):
        labels = set(
            train.loc[train["fold"] == fold_id, "sentiment_label"]
        )
        if labels != EXPECTED_LABELS:
            raise ValueError(
                f"fold {fold_id} doesn't have all classes: {sorted(labels)}"
            )

    ratio = len(test) / len(splits)
    if not (TEST_RATIO_MIN <= ratio <= TEST_RATIO_MAX):
        raise ValueError(f"test proportion {ratio:.3f} outside {TEST_RATIO_MIN:.2f}-{TEST_RATIO_MAX:.2f}")

    if set(test["sentiment_label"]) != EXPECTED_LABELS:
        raise ValueError("test set doesn't have all classes")

    positive_test = int((test["sentiment_label"] == "positive").sum())
    if positive_test < MIN_TEST_POSITIVE:
        raise ValueError(f"The test has only {positive_test} positive, minimum {MIN_TEST_POSITIVE}")

def write_splits(splits: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False, encoding="utf-8")

def write_report(full_df: pd.DataFrame, splits: pd.DataFrame, path: Path, input_hash: str) -> None:
    merged = splits.merge(
        full_df[
            [
                "id",
                "conversationId",
                "core",
                "sentiment_label",
                "needs_review",
                "lang",
                "source_batch",
                "batch_id"
            ]
        ],
        on="id",
        how="left",
        validate="one_to_one"
    )

    train = merged[merged["split"] == "train"]
    test = merged[merged["split"] == "test"]

    rows: list[tuple[str, object]] = [
        ("run_at", datetime.now(timezone.utc).isoformat()),
        ("seed", SEED),
        ("input_path", str(INPUT_PATH.relative_to(PROJECT_ROOT))),
        ("input_sha256", input_hash),
        ("input_rows", len(full_df)),
        ("split_rows", len(splits)),
        ("train_rows", len(train)),
        ("test_rows", len(test)),
        ("train_pct", round(len(train) / len(splits) * 100, 2)),
        ("test_pct", round(len(test) / len(splits) * 100, 2)),
        ("groups_total", int(full_df["group_id"].nunique())),
        ("groups_train", int(train["group_id"].nunique())),
        ("groups_test", int(test["group_id"].nunique())),
        ("max_group_size", int(full_df.groupby("group_id").size().max()))
    ]

    for label in ["negative", "netral", "positive"]:
        rows.append((f"train_{label}", int((train["sentiment_label"] == label).sum())))
        rows.append((f"test_{label}", int((test["sentiment_label"] == label).sum())))
        rows.append((f"test_{label}_pct", round((test["sentiment_label"] == label).mean() * 100, 2)))

    rows.append(("train_needs_review_true", int(train["needs_review"].sum())))
    rows.append(("test_needs_review_true", int(test["needs_review"].sum())))

    for lang in sorted(full_df["lang"].dropna().unique()):
        rows.append((f"train_lang_{lang}", int((train["lang"] == lang).sum())))
        rows.append((f"test_lang_{lang}", int((test["lang"] == lang).sum())))

    for batch in sorted(full_df["source_batch"].dropna().unique()):
        rows.append((f"train_source_batch:{batch}", int((train["source_batch"] == batch).sum())))
        rows.append((f"test_source_batch:{batch}", int((test["source_batch"] == batch).sum())))

    for bid in sorted(full_df["batch_id"].dropna().unique()):
        rows.append((f"train_batch_{bid}", int((train["batch_id"] == bid).sum())))
        rows.append((f"test_batch_{bid}", int((test["batch_id"] == bid).sum())))

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(path, index=False, encoding="utf-8")

def main() -> None:
    df = load_modeling_data(INPUT_PATH)
    input_hash = sha256(INPUT_PATH.read_bytes()).hexdigest()

    groups = build_leakage_groups(df)
    df = df.assign(group_id=groups)

    train, test = assign_test_holdout(df)
    train = assign_cv_folds(train)

    splits = build_splits_table(train, test)
    validate_splits(df, splits)

    write_splits(splits, SPLITS_PATH)
    write_report(df, splits, REPORT_PATH, input_hash)

    print(f"Input rows : {len(df)}")
    print(f"Train rows : {len(train)}")
    print(f"Test rows  : {len(test)}")
    print(f"Groups     : {df['group_id'].nunique()}")
    print()

    summary = (
        splits.merge(
            df[["id", "sentiment_label"]],
            on="id",
            how="left",
            validate="one_to_one"
        )
        .groupby(["split", "sentiment_label"])
        .size()
    )
    print(summary.to_string())
    print()
    print(f"Wrote: {SPLITS_PATH}")
    print(f"Wrote: {REPORT_PATH}")

if __name__ == "__main__":
    main()