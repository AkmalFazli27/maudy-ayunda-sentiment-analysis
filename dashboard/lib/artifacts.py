# read the precomputed artifacts written by build_artifacts.py
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARTIFACTS = ("overview", "sentiment", "topics", "evaluation")

@st.cache_data(show_spinner=False)
def load(name: str) -> dict:
    if name not in ARTIFACTS:
        raise ValueError(f"Unknown artifact: {name!r}. Expected one of {ARTIFACTS}")
    path = DATA_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} is missing. Run: uv run python dashboard/build_artifacts.py"
        )
    return json.loads(path.read_text(encoding="utf-8"))