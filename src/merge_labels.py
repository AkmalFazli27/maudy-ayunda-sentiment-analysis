from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BAT_DIR = PROJECT_ROOT / "data" / "interim" / "batches"
TO_LABEL = PROJECT_ROOT / "data" / "interim" / "to_label.csv"
FINAL = PROJECT_ROOT / "data" / "interim" / "final_labeled.csv"
REPORT = PROJECT_ROOT / "data" / "reports" / "final_distribution.csv"
CONFLICTS = PROJECT_ROOT / "data" / "reports" / "dup_conflicts.csv"
VALID = {"positive", "netral", "negative", "uncertain"}