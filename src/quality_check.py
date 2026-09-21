from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "deduplicated.csv"
SCORED_PATH = PROJECT_ROOT / "data" / "interim" / "qc_scored.csv"
KEEP_PATH = PROJECT_ROOT / "data" / "interim" / "keep_for_labeling.csv"
REVIEW_PATH = PROJECT_ROOT / "data" / "interim" / "needs_review.csv"
EXCLUDED_PATH = PROJECT_ROOT / "data" / "interim" / "excluded.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "quality_report.csv"