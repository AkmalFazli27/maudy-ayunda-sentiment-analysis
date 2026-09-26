import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = PROJECT_ROOT / "data" / "interim" / "batches"

LABEL_MAP = {"1": "positive", "2": "netral", "3": "negative", "4": "uncertain"}
VALID = set(LABEL_MAP.values())
