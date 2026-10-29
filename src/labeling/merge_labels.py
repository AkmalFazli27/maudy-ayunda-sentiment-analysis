from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BAT_DIR = PROJECT_ROOT / "data" / "interim" / "batches"
TO_LABEL = PROJECT_ROOT / "data" / "interim" / "to_label.csv"
FINAL = PROJECT_ROOT / "data" / "interim" / "final_labeled.csv"
REPORT = PROJECT_ROOT / "data" / "reports" / "final_distribution.csv"
CONFLICTS = PROJECT_ROOT / "data" / "reports" / "dup_conflicts.csv"
VALID = {"positive", "netral", "negative", "uncertain"}
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string",
}

def main() -> int:
    base = pd.read_csv(TO_LABEL, dtype=ID_DTYPES, low_memory=False)
    files = sorted(BAT_DIR.glob("batch_*.labeled.csv"))
    lab = pd.concat([pd.read_csv(f, dtype=ID_DTYPES) for f in files],
                    ignore_index=True) if files else pd.DataFrame()
    print(f"batch input: {len(files)}/14 | labeled rows: {len(lab)}")
    missing = set(base["id"]) - set(lab.loc[lab["sentiment_label"].isin(VALID), "id"])
    print(f"not complete: {len(missing)}")
    if len(lab):
        g = lab.groupby("text_norm")["sentiment_label"].nunique()
        conf = g[g > 1]
        print(f"duplicate group conflict: {len(conf)}")
        if len(conf):
            lab[lab["text_norm"].isin(conf.index)].sort_values("text_norm") \
               .to_csv(CONFLICTS, index=False, encoding="utf-8")
    if missing or not len(lab):
        return 0
    full = base.merge(lab[["id", "sentiment_label", "labeled_at", "batch_id"]], on="id")
    full.to_csv(FINAL, index=False, encoding="utf-8")
    vc = full["sentiment_label"].value_counts()
    certain = vc.drop("uncertain", errors="ignore").sum()
    rep = pd.DataFrame([{"sentiment": s, "n": int(vc.get(s, 0)),
                         "pct_of_certain": round(vc.get(s, 0) / certain * 100, 1) if s != "uncertain" else None,
                         "pct_of_all": round(vc.get(s, 0) / len(full) * 100, 1)}
                        for s in ["positive", "netral", "negative", "uncertain"]])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(REPORT, index=False, encoding="utf-8")
    print(rep.to_string(index=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
