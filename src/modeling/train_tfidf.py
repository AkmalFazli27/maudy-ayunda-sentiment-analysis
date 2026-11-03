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