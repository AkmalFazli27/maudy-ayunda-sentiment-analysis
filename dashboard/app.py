# entrypoint: page config, navigation, sidebar
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))

from lib.artifacts import load
from lib.i18n import LANGUAGES, fmt_int, set_lang, t
