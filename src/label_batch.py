import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = PROJECT_ROOT / "data" / "interim" / "batches"

LABEL_MAP = {"1": "positive", "2": "netral", "3": "negative", "4": "uncertain"}
VALID = set(LABEL_MAP.values())

def load_batch(bid: str) -> tuple[pd.DataFrame, Path]:
    src = BATCH_DIR / f"batch_{bid}.csv"
    prog = BATCH_DIR / f"batch_{bid}.labeled.csv"
    df = pd.read_csv(prog if prog.exists() else src,
                     dtype={"id": "string"}, low_memory=False)
    df["sentiment_label"] = df["sentiment_label"].fillna("").astype(str)
    bad = set(df.loc[df["sentiment_label"] != "", "sentiment_label"]) - VALID
    assert not bad, f"invalid label in file: {bad}"
    return df, prog

def show(row, i, n):
    print("=" * 72)
    print(f"[{i}/{n}] id={row['id']} | lang={row['lang']} "
          f"| has_maudy={row['has_maudy']} | has_issue={row['has_issue_kw']} "
          f"| len={row['text_norm_len']} | qc={row['qc_status']}/{row['filter_reason']}")
    print("-" * 72)
    print(row["text"])