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
EXPECTED_NEEDS_REVIEW = 299
EXPECTED_SPLITS = {"train", "test"}
EXPECTED_FOLDS = {0, 1, 2, 3, 4}