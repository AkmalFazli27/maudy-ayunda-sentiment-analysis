from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KEEP = PROJECT_ROOT / "data" / "interim" / "keep_for_labeling.csv"
REVIEW = PROJECT_ROOT / "data" / "interim" / "needs_review.csv"
OUT = PROJECT_ROOT / "data" / "interim" / "to_label.csv"
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string",
}

def main() -> int:
    k = pd.read_csv(KEEP, dtype=ID_DTYPES, low_memory=False)
    r = pd.read_csv(REVIEW, dtype=ID_DTYPES, low_memory=False)
    df = pd.concat([k, r], ignore_index=True)
    df = df.sort_values(by=["qc_status", "id"], kind="mergesort").reset_index(drop=True)
    assert len(df) == 1305, len(df)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"to_label={len(df)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
