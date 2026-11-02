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