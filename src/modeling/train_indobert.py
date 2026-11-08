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

def default_project_root() -> Path:
    if (KAGGLE_INPUT_ROOT / "data" / "processed" / "modeling.csv").is_file():
        return KAGGLE_INPUT_ROOT
    return SCRIPT_PROJECT_ROOT

def default_out_dir() -> Path:
    if KAGGLE_OUTPUT_ROOT.is_dir():
        return KAGGLE_OUTPUT_ROOT
    return default_project_root() / "data" / "reports"

def configure_paths(project_root: Path) -> None:
    common.MODELING_PATH = project_root / "data" / "processed" / "modeling.csv"
    common.SPLITS_PATH = project_root / "data" / "processed" / "splits.csv"

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def fold_class_weight(frame: pd.DataFrame) -> dict[str, float]:
    encoded = frame["sentiment_label"].map(LABEL_TO_ID).to_numpy()
    weights = class_weights(encoded)
    return {ID_TO_LABEL[index]: value for index, value in weights.items()}

def class_weight_tensor(frame: pd.DataFrame, device: torch.device) -> torch.Tensor:
    weights = fold_class_weight(frame)
    values = [weights[label] for label in LABELS]
    return torch.tensor(values, dtype=torch.float, device=device)

class TweetDataset(Dataset):
    def __init__(self, encodings: list[list[int]], labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index) -> dict:
        return {
            "input_ids": self.encodings[index],
            "label": int(self.labels[index])
        }