from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

SCRIPT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_INPUT_ROOT = Path("/kaggle/input/datasets/akmalfazli/maudy-sentiment")
KAGGLE_OUTPUT_ROOT = Path("/kaggle/working")

for candidate in (SCRIPT_PROJECT_ROOT / "src", KAGGLE_INPUT_ROOT / "src"):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import modeling.common as common
from modeling.common import (
    EXPECTED_FOLDS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    LABELS,
    bootstrap_macro_f1,
    class_weights,
    compute_metrics,
    get_fold,
    get_train_test,
    load_dataset,
    save_predictions,
    summarize_folds
)

DEFAULT_MODEL = "indolem/indobertweet-base-uncased"