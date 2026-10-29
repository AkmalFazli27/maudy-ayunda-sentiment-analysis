from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "merged_data.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "interim" / "deduplicated.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "dedup_report.csv"
ID_DTYPES = {
    "id": "string",
    "conversationId": "string",
    "inReplyToId": "string",
    "inReplyToUserId": "string",
}

REQUIRED_COLUMNS = {"id", "text", "source_batch", "merge_source_file", "createdAt"}

def load_merged(input_path: Path) -> pd.DataFrame:
    if not input_path.is_file():
        raise FileNotFoundError(f"Merge file does not exist: {input_path}")
    frame = pd.read_csv(
        input_path,
        dtype=ID_DTYPES,
        encoding="utf-8",
        low_memory=False,
    )
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Required field is missing: {sorted(missing)}")
    return frame

def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["id_str"] = out["id"].astype("string").str.strip()
    out["created_parsed"] = pd.to_datetime(
        out["createdAt"],
        format="%a %b %d %H:%M:%S %z %Y",
        errors="coerce",
        utc=True,
    )
    out["source_batch"] = out["source_batch"].astype(str).str.strip()
    out["merge_source_file"] = out["merge_source_file"].astype(str).str.strip()
    return out

def build_text_norm(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.lower()
    s = s.str.replace(r"http\S+", "", regex=True)
    s = s.str.replace(r"@\w+", "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s

def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    valid_mask = frame["id_str"].notna() & frame["id_str"].ne("")
    valid = frame.loc[valid_mask].copy()
    invalid = len(frame) - len(valid)

    ordered = valid.sort_values(
        by=["id_str", "created_parsed", "source_batch"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    primary = ordered.drop_duplicates(subset=["id_str"], keep="first").copy()

    agg_batches = (
        valid.groupby("id_str")["source_batch"]
        .apply(lambda x: "|".join(sorted(set(x))))
    )
    agg_files = (
        valid.groupby("id_str")["merge_source_file"]
        .apply(lambda x: "|".join(sorted(set(x))))
    )
    agg_count = valid.groupby("id_str").size()

    primary["matched_batches"] = primary["id_str"].map(agg_batches)
    primary["matched_files"] = primary["id_str"].map(agg_files)
    primary["duplicate_count"] = primary["id_str"].map(agg_count).astype(int)
    primary["primary_source_batch"] = primary["source_batch"]

    tkey = primary["text"].astype(str).str.strip()
    dup_mask = tkey.duplicated(keep=False)
    primary["is_text_duplicate"] = dup_mask
    primary["text_duplicate_group"] = pd.NA
    if dup_mask.any():
        codes, _ = pd.factorize(tkey[dup_mask])
        primary.loc[dup_mask, "text_duplicate_group"] = codes + 1
    text_dup_groups = int(tkey[dup_mask].nunique()) if dup_mask.any() else 0

    primary["text_norm"] = build_text_norm(primary["text"])
    primary = primary.sort_values(
        by=["created_parsed", "id_str"], kind="mergesort"
    ).reset_index(drop=True)

    summary = {
        "total_in": len(frame),
        "invalid_id_dropped": invalid,
        "unique_out": len(primary),
        "extra_rows_removed": len(valid) - len(primary),
        "groups_with_dup": int((agg_count > 1).sum()),
        "text_dup_groups": text_dup_groups,
        "run_at": datetime.now(timezone.utc).isoformat(),
    }
    return primary, summary

def write_outputs(deduped: pd.DataFrame, summary: dict) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    drop_cols = ["id_str", "created_parsed"]
    deduped.drop(columns=drop_cols).to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    per_batch = (
        deduped.groupby("primary_source_batch").size()
        .reset_index(name="unique_kept")
        .sort_values("unique_kept", ascending=False)
    )
    report_rows = [{"metric": k, "value": v} for k, v in summary.items()]
    report_rows.append({"metric": "---per_batch---", "value": ""})
    for _, row in per_batch.iterrows():
        report_rows.append(
            {"metric": f"kept_from:{row['primary_source_batch']}", "value": int(row["unique_kept"])}
        )
    pd.DataFrame(report_rows).to_csv(REPORT_PATH, index=False, encoding="utf-8")

    print(f"Input: {summary['total_in']} rows")
    print(f"Unique output: {summary['unique_out']} rows")
    print(f"The excess is removed: {summary['extra_rows_removed']} rows")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Report: {REPORT_PATH}")

def main() -> int:
    frame = load_merged(INPUT_PATH)
    frame = normalize(frame)
    deduped, summary = deduplicate(frame)
    if deduped["id_str"].isna().any() or deduped["id_str"].eq("").any():
        raise ValueError("Validation failed: The output contains an empty ID")
    if not deduped["id_str"].is_unique:
        raise ValueError("Validation failed: The ID in the output is not unique")
    write_outputs(deduped, summary)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
