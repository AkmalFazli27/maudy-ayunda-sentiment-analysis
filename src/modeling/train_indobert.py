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

def make_collate(pad_token_id: int):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)

        for row, item in enumerate(batch):
            length = len(item["input_ids"])
            input_ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[row, :length] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    return collate

def frame_to_lists(frame: pd.DataFrame, encoding_by_id: dict[str, list[int]]) -> tuple[list[list[int]], list[int]]:
    encodings = [encoding_by_id[str(text_id)] for text_id in frame["id"]]
    labels = [LABEL_TO_ID[label] for label in frame["sentiment_label"]]
    return encodings, labels

def build_model(model_name: str, device: torch.device):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True
    )
    return model.to(device)

def train_epoch(
    model, loader, optimizer, scheduler,
    criterion, device, scaler, use_fp16: bool
) -> float:
    model.train()
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits.float(), labels)

        if use_fp16:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item()

    return total_loss / max(1, len(loader))

def predict(model, loader, device) -> list[str]:
    model.eval()
    predictions: list[int] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())

    return [ID_TO_LABEL[index] for index in predictions]