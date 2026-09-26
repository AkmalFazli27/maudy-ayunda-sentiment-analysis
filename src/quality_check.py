from datetime import datetime, timezone
from pathlib import Path
import re

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "deduplicated.csv"
SCORED_PATH = PROJECT_ROOT / "data" / "interim" / "qc_scored.csv"
KEEP_PATH = PROJECT_ROOT / "data" / "interim" / "keep_for_labeling.csv"
REVIEW_PATH = PROJECT_ROOT / "data" / "interim" / "needs_review.csv"
EXCLUDED_PATH = PROJECT_ROOT / "data" / "interim" / "excluded.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "quality_report.csv"

KEEP_LANGS = {"in", "en"}
SHORT_THRESHOLD = 40  # text_norm < 40 -> NEEDS_REVIEW

MAUDY_PATTERN = r"maudy|ayunda"
ISSUE_PATTERN = (
    r"mindfulness|tone.?deaf|privilege|priviledge|privilese|"
    r"napak tanah|nirempati|nir empati|tidak berempati|kurang empati|"
    r"minta maaf|klarifikasi|permintaan maaf|tidak peka|kurang peka|"
    r"tidak sensitif|kurang sensitif|tidak empati|elit|elite|orang kaya|"
    r"kalangan atas|membumi|buku mahal|baca buku|beli buku|minat baca|"
    r"literasi|bad news|berita buruk|berita|buruk"
)
SPAM_PROMO_PATTERN = r"slot|gacor|maxwin|togel|judi|open BO|promo|diskon"

URL_RE = re.compile(r"http\S+")
MENTION_RE = re.compile(r"@\w+")

def core_text(s: str) -> str:
    s = URL_RE.sub("", str(s))
    s = MENTION_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load() -> pd.DataFrame:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"There's no input: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH, dtype={"id": "string"}, low_memory=False, encoding="utf-8")
    if "text_norm" not in df.columns or "lang" not in df.columns:
        raise ValueError("The text_norm/lang column is missing from deduplicated.csv")
    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text_len"] = out["text"].astype(str).str.len()
    out["text_norm_len"] = out["text_norm"].astype(str).str.len()

    out.loc[out["text_norm"].isna(), "text_norm_len"] = -1
    norm = out["text_norm"].fillna("")
    out["has_maudy"] = norm.str.contains(MAUDY_PATTERN, case=False, regex=True)
    out["has_issue_kw"] = norm.str.contains(ISSUE_PATTERN, case=False, regex=True)
    out["core"] = out["text_norm"].fillna("").map(core_text)
    out["core_len"] = out["core"].str.len()
    out["has_spam_promo"] = norm.str.contains(SPAM_PROMO_PATTERN, case=False, regex=True)
    out["has_url"] = out["text"].astype(str).str.contains(r"http\S+|t\.co/", regex=True)
    created = pd.to_datetime(
        out["createdAt"], format="%a %b %d %H:%M:%S %z %Y",
        errors="coerce", utc=True
    )
    out["created_invalid"] = created.isna()
    return out

def classify(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["qc_status"] = "KEEP"
    out["filter_reason"] = ""

    def set_row(mask, status, reason):
        idx = out.loc[mask & (out["qc_status"] == "KEEP")].index
        out.loc[idx, "qc_status"] = status
        out.loc[idx, "filter_reason"] = reason

    # empty / url only -> excluded
    set_row((out["text_norm"].isna()) | (out["core_len"] < 5), "EXCLUDE", "excluded:empty_or_url_only")
    # language except in/en -> excluded
    non_lang = ~out["lang"].isin(list(KEEP_LANGS))
    for lang, grp in out.loc[non_lang].groupby(out.loc[non_lang, "lang"].astype(str)):
        out.loc[(out["qc_status"] == "KEEP") & (out.index.isin(grp.index)),
                ["qc_status", "filter_reason"]] = ["EXCLUDE", f"excluded:lang_excluded:{lang}"]

    # conservative spam (promo + url) -> exclude
    set_row(out["has_spam_promo"] & out["has_url"],
            "EXCLUDE", "excluded:spam_promo_url")
    # strict off-topic rule: without Maudy and without issue-related keywords -> exclude
    set_row(~out["has_maudy"] & ~out["has_issue_kw"],
            "EXCLUDE", "excluded:off_topic")
    # implicit: an issue exists but is unnamed -> review (do not exclude)
    set_row(~out["has_maudy"] & out["has_issue_kw"],
            "NEEDS_REVIEW", "needs_review:no_maudy_but_has_issue")
    # short -> review only, never exclude.
    set_row(out["text_norm_len"] < SHORT_THRESHOLD,
            "NEEDS_REVIEW", "needs_review:short_lt40")
    # uncertain -> review
    set_row(out["created_invalid"],
            "NEEDS_REVIEW", "needs_review:invalid_createdAt")
    dup_norm = out["text_norm"].fillna("__NA__").duplicated(keep=False)
    set_row(dup_norm & (out["text_norm"].notna()),
            "NEEDS_REVIEW", "needs_review:duplicate_text_norm")
    set_row(out["has_maudy"] & ~out["has_issue_kw"],
            "NEEDS_REVIEW", "needs_review:maudy_without_issue_kw")
    out["qc_run_at"] = datetime.now(timezone.utc).isoformat()
    return out

def main() -> int:
    df = load()
    feat = build_features(df)
    scored = classify(feat)
    if "fiter_reason" in scored.columns:
        mask = scored["filter_reason"].isna() & scored["fiter_reason"].notna()
        scored.loc[mask, "filter_reason"] = scored.loc[mask, "fiter_reason"]
        scored = scored.drop(columns=["fiter_reason"])
    SCORED_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(SCORED_PATH, index=False, encoding="utf-8")
    scored.loc[scored["qc_status"] == "KEEP"].to_csv(KEEP_PATH, index=False, encoding="utf-8")
    scored.loc[scored["qc_status"] == "NEEDS_REVIEW"].to_csv(REVIEW_PATH, index=False, encoding="utf-8")
    scored.loc[scored["qc_status"] == "EXCLUDE"].to_csv(EXCLUDED_PATH, index=False, encoding="utf-8")

    rows = [{"metric": "qc_total", "value": len(scored)}]
    for s, n in scored["qc_status"].value_counts().items():
        rows.append({"metric": f"qc_{s}", "value": int(n)})
    for r, n in scored.loc[scored["filter_reason"] != "", "filter_reason"].value_counts().head(30).items():
        rows.append({"metric": f"reason:{r}", "value": int(n)})
    pd.DataFrame(rows).to_csv(REPORT_PATH, index=False, encoding="utf-8")
    print(f"KEEP={int((scored['qc_status']=='KEEP').sum())} "
          f"REVIEW={int((scored['qc_status']=='NEEDS_REVIEW').sum())} "
          f"EXCLUDE={int((scored['qc_status']=='EXCLUDE').sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())