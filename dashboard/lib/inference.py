# model loading and prediction for the live demo.

# only page 4 imports this module. pages 1-3 stay on JSON artifacts so they
# never pay the torch import or the 442 MB download.

from __future__ import annotations

import json
import os
import sys
import urllib.request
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

def _get_setting(name: str) -> str | None:
    """Return a non-empty setting from env or Streamlit secrets, or None."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        secret_val = st.secrets.get(name, "")
    except Exception:
        return None
    value = str(secret_val).strip() if secret_val else ""
    return value or None


def _get_remote_space_id() -> str | None:
    """Return configured HF Space ID from env or Streamlit secrets, or None."""
    return _get_setting("INDOBERT_SPACE_ID")


def _get_hf_token() -> str | None:
    """Return optional HF token for private Spaces from env or Streamlit secrets."""
    return _get_setting("HF_TOKEN")


def _space_base_url(space_id: str) -> str:
    """Normalize an HF Space ID or URL to its *.hf.space base URL."""
    raw = space_id.strip().rstrip("/")
    if raw.startswith(("http://", "https://")):
        if "huggingface.co/spaces/" in raw:
            after = raw.split("huggingface.co/spaces/", 1)[1].strip("/")
            parts = [part for part in after.split("/") if part]
            if len(parts) < 2:
                raise ValueError(f"Invalid INDOBERT_SPACE_ID: {space_id!r}")
            owner = parts[0].lower().replace("_", "-")
            name = parts[1].lower().replace("_", "-")
            return f"https://{owner}-{name}.hf.space"
        return raw

    parts = raw.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid INDOBERT_SPACE_ID: {space_id!r}")
    owner = parts[0].lower().replace("_", "-")
    name = parts[1].lower().replace("_", "-")
    return f"https://{owner}-{name}.hf.space"


def _predict_indobert_remote(text: str, space_id: str) -> dict[str, float]:
    """Call the remote Gradio ZeroGPU Space REST API for IndoBERT probabilities."""
    base_url = _space_base_url(space_id)
    endpoint = f"{base_url}/gradio_api/call/predict"
    token = _get_hf_token()

    post_headers = {"Content-Type": "application/json"}
    if token:
        post_headers["Authorization"] = f"Bearer {token}"

    post_req = urllib.request.Request(
        endpoint,
        data=json.dumps({"data": [text]}).encode("utf-8"),
        headers=post_headers,
        method="POST",
    )
    with urllib.request.urlopen(post_req, timeout=60) as resp:
        post_payload = json.loads(resp.read().decode("utf-8"))

    event_id = post_payload.get("event_id")
    if not event_id:
        raise ValueError(f"Missing event_id from IndoBERT Space {space_id!r}: {post_payload}")

    sse_headers = {"Authorization": f"Bearer {token}"} if token else {}
    sse_req = urllib.request.Request(
        f"{endpoint}/{event_id}",
        headers=sse_headers,
        method="GET",
    )
    current_event: str | None = None
    result = None
    with urllib.request.urlopen(sse_req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event:"):
                current_event = line[6:].strip()
            elif line.startswith("data:"):
                data_str = line[5:].strip()
                if current_event == "error":
                    raise RuntimeError(f"IndoBERT Space error: {data_str}")
                if current_event == "complete":
                    payload = json.loads(data_str)
                    result = payload[0] if isinstance(payload, list) and payload else payload
                    break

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