from __future__ import annotations

import html
import re
import unicodedata

import pandas as pd

URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\bt\.co/\S+)", re.IGNORECASE
)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
ELONGATION_RE = re.compile(r"([^\W\d_])\1{2,}")
WHITESPACE_RE = re.compile(r"\s+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
INVISIBLE_RE = re.compile("[\u200b\ufeff]")
VARIATION_RE = re.compile("[\ufe0e\ufe0f]")

CHAR_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2026": "...",
    "\u00a0": " ",
})

def clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""

    text = html.unescape(value)
    text = text.translate(CHAR_MAP)
    text = INVISIBLE_RE.sub("", text)
    text = CONTROL_RE.sub(" ", text)
    text = text.lower()
    text = unicodedata.normalize("NFC", text)
    text = VARIATION_RE.sub("", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = ELONGATION_RE.sub(r"\1\1", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()

def clean_series(series: pd.Series) -> pd.Series:
    return series.map(clean_text)