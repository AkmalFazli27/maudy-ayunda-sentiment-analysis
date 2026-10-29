from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "data" / "interim" / "to_label.csv"
OUT_DIR = PROJECT_ROOT / "data" / "interim" / "batches"
BATCH_SIZE = 100
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string",
}
KEEP_COLS = ["id", "text", "text_norm", "lang", "has_maudy",
             "has_issue_kw", "text_norm_len", "qc_status", "filter_reason"]

def main() -> int:
    df = pd.read_csv(SRC, dtype=ID_DTYPES, low_memory=False)
    assert len(df) == 1305, f"expected 1305, got {len(df)}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i in range(0, len(df), BATCH_SIZE):
        chunk = df.iloc[i:i + BATCH_SIZE][KEEP_COLS].copy()
        bid = f"{i // BATCH_SIZE + 1:02d}"
        chunk.insert(0, "batch_id", bid)
        chunk.insert(1, "row_in_batch", range(1, len(chunk) + 1))
        chunk["sentiment_label"] = ""
        chunk["labeled_at"] = ""
        chunk.to_csv(OUT_DIR / f"batch_{bid}.csv", index=False, encoding="utf-8")
        manifest.append({"batch_id": bid, "n_rows": len(chunk),
                         "n_keep": int((chunk["qc_status"] == "KEEP").sum()),
                         "n_review": int((chunk["qc_status"] == "NEEDS_REVIEW").sum())})
    pd.DataFrame(manifest).to_csv(OUT_DIR / "manifest.csv", index=False)
    print(f"batches={len(manifest)} rows={len(df)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
