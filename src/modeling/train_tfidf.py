from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from modeling.common import (
    EXPECTED_FOLDS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    bootstrap_macro_f1,
    class_weights,
    compute_metrics,
    get_fold,
    get_train_test,
    load_dataset,
    save_predictions,
    summarize_folds
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "reports"
RANDOM_STATE = 42

# C grids are deliberately small: 856 training rows cannot support more
MODEL_GRID = {
    "logreg": [0.5, 1.0, 2.0],
    "linear_svc": [0.1, 0.5, 1.0],
}
MIN_DF_GRID = (1, 2)

def build_configs() -> list[dict]:
    return [
        {"model": model, "C": c, "min_df": min_df}
        for model, c_values in MODEL_GRID.items()
        for c in c_values
        for min_df in MIN_DF_GRID
    ]

def fold_class_weight(frame: pd.DataFrame) -> dict[str, float]:
    # balanced weights for one training fold, keyed by label name
    encoded = frame["sentiment_label"].map(LABEL_TO_ID).to_numpy()
    weights = class_weights(encoded)
    return {ID_TO_LABEL[idx]: value for idx, value in weights.items()}