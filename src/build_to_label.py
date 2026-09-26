from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEEP = PROJECT_ROOT / "data" / "interim" / "keep_for_labeling.csv"
REVIEW = PROJECT_ROOT / "data" / "interim" / "needs_review.csv"
OUT = PROJECT_ROOT / "data" / "interim" / "to_label.csv"
