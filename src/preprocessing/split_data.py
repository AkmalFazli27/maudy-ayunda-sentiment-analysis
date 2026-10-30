from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "modeling.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "split_report.csv"