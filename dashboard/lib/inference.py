# model loading and prediction for the live demo.

# only page 4 imports this module. pages 1-3 stay on JSON artifacts so they
# never pay the torch import or the 442 MB download.

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer
)

from modeling.common import get_train_test, load_dataset
from modeling.train_tfidf import build_pipeline, fold_class_weight
from preprocessing.clean_text import clean_text

MODEL_ID = "xiamengs/indobert-maudy-sentiment"
MAX_LEN = 256
LABELS = ("negative", "netral", "positive")
EXPECTED_LABELS = {index: label for index, label in enumerate(LABELS)}

