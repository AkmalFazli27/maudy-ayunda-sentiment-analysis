from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_recall_fscore_support

from preprocessing.clean_text import clean_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELING_PATH = PROJECT_ROOT / "data" / "processed" / "modeling.csv"
SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"

ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "group_id": "string",
}

LABELS = ["negative", "netral", "positive"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

EXPECTED_ROWS = 1069
EXPECTED_SPLIT_COUNTS = {"train": 856, "test": 213}
EXPECTED_CLASS_COUNTS = {"negative": 838, "netral": 149, "positive": 82}
EXPECTED_TEST_CLASS_COUNTS = {"negative": 167, "netral": 30, "positive": 16}
EXPECTED_NEEDS_REVIEW = 299
EXPECTED_SPLITS = {"train", "test"}
EXPECTED_FOLDS = {0, 1, 2, 3, 4}

def validate_dataset(frame: pd.DataFrame) -> None:
    required = [
        "id", "sentiment_label", "split", "fold", "group_id",
        "conversationId", "text_clean", "needs_review",
    ]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    null_counts = frame[required].isna().sum()
    if null_counts.any():
        bad = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Null values found: {bad}")
    
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(frame)}")

    if frame["id"].duplicated().any():
        raise ValueError("Duplicate id found")

    if set(frame["sentiment_label"]) - set(LABELS):
        raise ValueError(f"Unexpected labels: {set(frame['sentiment_label']) - set(LABELS)}")

    if set(frame["split"]) != EXPECTED_SPLITS:
        raise ValueError(f"Unexpected splits: {set(frame['split'])}")

    split_counts = frame["split"].value_counts().to_dict()
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Split counts drifted: {split_counts}")

    class_counts = frame["sentiment_label"].value_counts().to_dict()
    if class_counts != EXPECTED_CLASS_COUNTS:
        raise ValueError(f"Class counts drifted: {class_counts}")

    if int(frame["needs_review"].sum()) != EXPECTED_NEEDS_REVIEW:
        raise ValueError("needs_review count drifted")

    if frame["text_clean"].eq("").any():
        raise ValueError("clean_text produced at least one empty string")

    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"]

    test_counts = test["sentiment_label"].value_counts().to_dict()
    if test_counts != EXPECTED_TEST_CLASS_COUNTS:
        raise ValueError(f"Test class counts drifted: {test_counts}")

    if not test["fold"].eq(-1).all():
        raise ValueError("Every test row must have fold=-1")

    if set(train["fold"]) != EXPECTED_FOLDS:
        raise ValueError(f"Unexpected train folds: {set(train['fold'])}")

    # leakage at the grouping level
    shared_groups = set(train["group_id"]) & set(test["group_id"])
    if shared_groups:
        raise ValueError(f"{len(shared_groups)} group_id cross train/test")

    # leakage at the text level, after cleaning
    shared_text = set(train["text_clean"]) & set(test["text_clean"])
    if shared_text:
        sample = next(iter(shared_text))[:120]
        raise ValueError(
            f"{len(shared_text)} cleaned texts appear in both splits, "
            f"e.g. {sample!r}"
        )

    # cleaning must not create contradictions
    conflicts = frame.groupby("text_clean")["sentiment_label"].nunique()
    if (conflicts > 1).any():
        raise ValueError(f"{int((conflicts > 1).sum())} cleaned texts have conflicting labels")

def load_dataset() -> pd.DataFrame:
    if not MODELING_PATH.is_file():
        raise FileNotFoundError(f"Missing input: {MODELING_PATH}")
    if not SPLITS_PATH.is_file():
        raise FileNotFoundError(f"Missing input: {SPLITS_PATH}")

    modeling = pd.read_csv(MODELING_PATH, dtype=ID_DTYPES, encoding="utf-8", low_memory=False)
    splits = pd.read_csv(SPLITS_PATH, dtype=ID_DTYPES, encoding="utf-8", low_memory=False)

    if modeling["id"].duplicated().any():
        raise ValueError("modeling.csv has duplicate id")
    if splits["id"].duplicated().any():
        raise ValueError("splits.csv has duplicate id")
    if set(modeling["id"]) != set(splits["id"]):
        raise ValueError("modeling.csv and splits.csv cover different ids")
    if modeling["core"].isna().any():
        raise ValueError("modeling.csv has null core")

    frame = modeling.merge(splits, on="id", how="left", validate="one_to_one")
    frame["core"] = frame["core"].astype(str)
    frame["text_clean"] = frame["core"].map(clean_text)

    # "True"/"False" strings must not go through astype(bool)
    frame["needs_review"] = (frame["needs_review"].astype(str).str.lower().isin(["true", "1", "t"]))

    frame = frame.sort_values("id", kind="mergesort").reset_index(drop=True)
    validate_dataset(frame)
    return frame

def get_train_test(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Empty train or test split")
    return train, test

def get_fold(frame: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if fold not in EXPECTED_FOLDS:
        raise ValueError(f"fold must be one of {sorted(EXPECTED_FOLDS)}")
    if "split" not in frame.columns:
        raise ValueError("get_fold requires a 'split' column")

    train = frame[frame["split"] == "train"]
    if train.empty:
        raise ValueError("No train rows passed to get_fold")

    train_part = train[train["fold"] != fold].reset_index(drop=True)
    val_part = train[train["fold"] == fold].reset_index(drop=True)
    if train_part.empty or val_part.empty:
        raise ValueError(f"Fold {fold} is empty")
    return train_part, val_part

def summarize_folds(fold_metrics: list[dict], metric: str = "macro_f1") -> dict[str, float | int]:
    if not fold_metrics:
        raise ValueError("fold_metrics is empty")
    values = np.array([m[metric] for m in fold_metrics], dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "n_folds": int(len(values)),
    }

def compute_metrics(y_true, y_pred) -> dict[str, float | int]:
    unknown = (set(y_true) | set(y_pred)) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred length mismatch")

    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)

    metrics: dict[str, float | int] = {
        "n": int(len(y_true)),
        "macro_f1": float(macro_f1)
    }
    for label, p, r, f, s in zip(LABELS, precision, recall, f1, support):
        metrics[f"precision_{label}"] = float(p)
        metrics[f"recall_{label}"] = float(r)
        metrics[f"f1_{label}"] = float(f)
        metrics[f"support_{label}"] = int(s)
    return metrics

def class_weights(y) -> dict[int, float]:
    # balanced class weights, identical for every model
    # matches sklearn's class_weight='balanced':
    # n_samples / (n_classes * count_per_class)
    # expects y already encoded with LABEL_TO_ID
    
    y = np.asarray(y)
    counts = np.bincount(y, minlength=len(LABELS)).astype(float)
    if (counts == 0).any():
        raise ValueError("At least one class is missing from y")
    weights = len(y) / (len(LABELS) * counts)
    return {idx: float(w) for idx, w in enumerate(weights)}

def bootstrap_macro_f1(
    y_true, y_pred, n_boot: int = 1000, 
    seed: int = 42, alpha: float = 0.05
) -> dict[str, float | int]:
    # percentile bootstrap CI for macro-F1 on a single prediction set
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred length mismatch")

    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[i] = f1_score(
            y_true[idx], y_pred[idx], labels=LABELS,
            average="macro", zero_division=0
        )

    return {
        "mean": float(scores.mean()),
        "lo": float(np.quantile(scores, alpha / 2)),
        "hi": float(np.quantile(scores, 1 - alpha / 2)),
        "n_boot": int(n_boot)
    }

def bootstrap_macro_f1_diff(
    y_true, pred_a, pred_b,
    n_boot: int = 1000, seed: int = 42, alpha: float = 0.05
) -> dict[str, float | int]:
    # paired bootstrap CI for macro_f1(B) - macro_f1(A)
    # positive mean means B is better.
    
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a and pred_b must have equal length")

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_true[idx], pred_a[idx], labels=LABELS,
                        average="macro", zero_division=0)
        f1_b = f1_score(y_true[idx], pred_b[idx], labels=LABELS,
                        average="macro", zero_division=0)
        diffs[i] = f1_b - f1_a

    return {
        "mean": float(diffs.mean()),
        "lo": float(np.quantile(diffs, alpha / 2)),
        "hi": float(np.quantile(diffs, 1 - alpha / 2)),
        "p_b_better": float((diffs > 0).mean()),
        "n_boot": int(n_boot)
    }

def mcnemar(y_true, pred_a, pred_b) -> dict[str, float | int]:
    # exact mcnemar test on paired predictions

    # n_a_only: a correct and b wrong
    # n_b_only: b correct and a wrong
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a and pred_b must have equal length")

    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((~correct_a & correct_b).sum())
    discordant = a_only + b_only

    if discordant == 0:
        return {
            "n_a_only": a_only,
            "n_b_only": b_only,
            "p_value": 1.0,
            "statistic": 0.0
        }

    result = binomtest(b_only, discordant, p=0.5, alternative="two-sided")
    return {
        "n_a_only": a_only,
        "n_b_only": b_only,
        "p_value": float(result.pvalue),
        "statistic": float(result.statistic)
    }

def validate_predictions(frame: pd.DataFrame) -> None:
    # reject prediction files that would corrupt a paired comparison
    required = {"id", "y_true", "prediction"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    if frame.empty:
        raise ValueError("Prediction frame is empty")

    if frame["id"].isna().any():
        raise ValueError("Prediction id contains nulls")

    if frame["id"].duplicated().any():
        raise ValueError("Prediction id contains duplicates")

    unknown = (set(frame["y_true"]) | set(frame["prediction"])) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected labels in predictions: {unknown}")

def save_predictions(predictions: pd.DataFrame, path: Path) -> None:
    validate_predictions(predictions)

    path.parent.mkdir(parents=True, exist_ok=True)
    out = predictions.copy()
    out["id"] = out["id"].astype("string")
    out = out.sort_values("id", kind="mergesort").reset_index(drop=True)
    out.to_csv(path, index=False, encoding="utf-8")

def load_predictions(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing predictions: {path}")

    frame = pd.read_csv(path, dtype={"id": "string"}, encoding="utf-8")
    validate_predictions(frame)
    return frame

def align_predictions(
    pred_a: pd.DataFrame, pred_b: pd.DataFrame, 
    name_a: str = "a", name_b: str = "b"
) -> pd.DataFrame:
    # merge two prediction files and prove they cover the same rows
    validate_predictions(pred_a)
    validate_predictions(pred_b)

    left = pred_a.rename(columns={"prediction": f"pred_{name_a}"})
    right = pred_b.rename(columns={"prediction": f"pred_{name_b}"})
    merged = left.merge(
        right, on=["id", "y_true"], how="inner", validate="one_to_one"
    )

    if len(merged) != len(pred_a) or len(merged) != len(pred_b):
        raise ValueError(
            "Prediction files cover different rows: "
            f"{len(pred_a)} vs {len(pred_b)}, merged {len(merged)}"
        )
    return merged