# model loading and prediction for the live demo.

# only page 4 imports this module. pages 1-3 stay on JSON artifacts so they
# never pay the torch import or the 442 MB download.

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modeling.common import get_train_test, load_dataset
from modeling.train_tfidf import build_pipeline, fold_class_weight
from preprocessing.clean_text import clean_text

MODEL_ID = "xiamengs/indobert-maudy-sentiment"
MAX_LEN = 256
LABELS = ("negative", "netral", "positive")
EXPECTED_LABELS = {index: label for index, label in enumerate(LABELS)}

@st.cache_resource(show_spinner="Fitting the TF-IDF baseline...")
def load_tfidf():
    frame = load_dataset()
    train, _ = get_train_test(frame)
    config = json.loads(
        (ROOT / "data" / "reports" / "tfidf_best_config.json").read_text(encoding="utf-8")
    )
    pipeline = build_pipeline(
        {"model": config["model"], "C": config["C"], "min_df": config["min_df"]},
        fold_class_weight(train)
    )
    pipeline.fit(train["text_clean"], train["sentiment_label"])
    return pipeline

def _get_remote_space_id() -> str | None:
    """Return configured HF Space ID from env or Streamlit secrets, or None."""
    space_id = os.environ.get("INDOBERT_SPACE_ID", "").strip()
    if space_id:
        return space_id
    try:
        secret_val = st.secrets.get("INDOBERT_SPACE_ID", "")
    except Exception:
        return None
    space_id = str(secret_val).strip() if secret_val else ""
    return space_id or None


@st.cache_resource(show_spinner="Connecting to IndoBERT ZeroGPU Space...")
def _get_gradio_client(space_id: str):
    """Create and cache a Gradio Client for remote IndoBERT inference."""
    from gradio_client import Client

    return Client(space_id)


def _predict_indobert_remote(text: str, space_id: str) -> dict[str, float]:
    """Call the remote Gradio ZeroGPU Space for IndoBERT sentiment probabilities."""
    result = _get_gradio_client(space_id).predict(text, api_name="/predict")
    if not isinstance(result, dict) or not all(label in result for label in LABELS):
        raise ValueError(f"Unexpected response from IndoBERT Space {space_id!r}: {result}")
    return {label: float(result[label]) for label in LABELS}


@st.cache_resource(show_spinner="Loading IndoBERT from the Hub (442 MB, first run only)...")
def load_indobert():
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    labels = {int(key): value for key, value in model.config.id2label.items()}
    if labels != EXPECTED_LABELS:
        raise ValueError(f"Unexpected label mapping from the Hub: {labels}")
    model.config.id2label = labels
    model.eval()
    return tokenizer, model

def predict_tfidf(text: str) -> dict[str, float]:
    pipeline = load_tfidf()
    probabilities = pipeline.predict_proba([clean_text(text)])[0]
    return {label: float(p) for label, p in zip(pipeline.classes_, probabilities)}

def predict_indobert(text: str) -> dict[str, float]:
    space_id = _get_remote_space_id()
    if space_id is not None:
        return _predict_indobert_remote(text, space_id)

    import torch

    tokenizer, model = load_indobert()
    encoded = tokenizer(
        [clean_text(text)],
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt"
    )
    with torch.no_grad():
        probabilities = model(**encoded).logits[0].softmax(-1)
    return {
        model.config.id2label[index]: float(probabilities[index])
        for index in range(len(probabilities))
    }