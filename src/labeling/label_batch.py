import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BATCH_DIR = PROJECT_ROOT / "data" / "interim" / "batches"
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string",
}

LABEL_MAP = {"1": "positive", "2": "netral", "3": "negative", "4": "uncertain"}
VALID = set(LABEL_MAP.values())

def load_batch(bid: str) -> tuple[pd.DataFrame, Path]:
    src = BATCH_DIR / f"batch_{bid}.csv"
    prog = BATCH_DIR / f"batch_{bid}.labeled.csv"
    df = pd.read_csv(prog if prog.exists() else src,
                     dtype=ID_DTYPES, low_memory=False)
    df["sentiment_label"] = df["sentiment_label"].fillna("").astype(str)
    df["labeled_at"] = df["labeled_at"].fillna("").astype(str)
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

def main() -> int:
    ap = argparse.ArgumentParser(description="Manual label 1 batch (1=positive 2=netral 3=negative 4=uncertain)")
    ap.add_argument("--batch", required=True, help="ex 01")
    df, prog = load_batch(ap.parse_args().batch)
    todo = df.index[df["sentiment_label"] == ""].tolist()
    print(f"batch {ap.parse_args().batch}: {len(df)-len(todo)}/{len(df)} already labeled")
    history: list = []
    i = 0
    while i < len(todo):
        idx = todo[i]
        show(df.loc[idx], i + 1, len(todo))
        ans = input("Label [1/2/3/4, u=undo, q=quit]: ").strip().lower()
        if ans == "q":
            break
        if ans == "u" and history:
            prev = history.pop()
            df.loc[prev, ["sentiment_label", "labeled_at"]] = ["", ""]
            i -= 1
            print("canceled, back to previous row")
            continue
        if ans not in LABEL_MAP:
            print("type 1, 2, 3, 4, u, or q"); continue
        df.loc[idx, "sentiment_label"] = LABEL_MAP[ans]
        df.loc[idx, "labeled_at"] = datetime.now(timezone.utc).isoformat()
        history.append(idx)
        df.to_csv(prog, index=False, encoding="utf-8")
        i += 1
    done = int((df["sentiment_label"] != "").sum())
    print(f"saved: {prog} ({done}/{len(df)})")
    print(df.loc[df["sentiment_label"] != "", "sentiment_label"].value_counts().to_string())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
