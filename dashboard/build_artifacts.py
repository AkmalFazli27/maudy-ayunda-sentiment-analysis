from __future__ import annotations
import json, re, sys
import pandas as pd
from pathlib import Path
from modeling.common import load_dataset, get_train_test

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "dashboard" / "data"
LABELS = ["negative", "netral", "positive"]

QUERY_GROUPS = {
    "privilege": ["privilege", "elit", "napak_tanah"],
    "tone_deaf": ["tone_deaf"],
    "no_name_issue": ["no_name_issue"],
    "berita_buruk": ["berita_buruk"],
    "mindfulness": ["mindfulness_13"],
    "minta_maaf": ["minta_maaf", "minta_maaf_ext"]
}

KEYWORDS = {
    "tone deaf": r"tone\s*deaf",
    "minta maaf": r"maaf",
    "napak tanah": r"napak\s*tanah",
    "privilege": r"privilege|privilese|hak istimewa",
    "mindfulness": r"mindfulness",
    "elit": r"\belit",
}

METHOD_NOTES = [
    "1,069 tweets were collected through 23 keyword queries aimed at controversy vocabulary.",
    "Class proportions reflect that sampling design and cannot be read as public opinion.",
    "299 rows (28%) are flagged needs_review; the overview can be filtered to exclude them.",
    "This corpus captures the argument, not the audience: median likes are 0 in every class.",
]

def jnum(value) -> float:
    # numpy to float python
    return float(round(float(value), 1))

