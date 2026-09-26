from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "data" / "interim" / "to_label.csv"
OUT_DIR = PROJECT_ROOT / "data" / "interim" / "batches"
BATCH_SIZE = 100
KEEP_COLS = ["id", "text", "text_norm", "lang", "has_maudy",
             "has_issue_kw", "text_norm_len", "qc_status", "filter_reason"]
