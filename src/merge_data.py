import os
import pathlib as Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = PROJECT_ROOT / "data" / "raw" / "batches"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MERGED_OUTPUT_PATH = INTERIM_DIR / "merged_data.csv"
REPORT_OUTPUT_PATH = PROJECT_ROOT / "data" / "reports" / "merge_report.json"

REQUIRED_COLUMNS = {
    "type",
    "id",
    "url",
    "text",
    "createdAt",
    "lang",
    "isReply",
    "inReplyToId",
    "conversationId",
    "retweetCount",
    "replyCount",
    "likeCount",
    "quoteCount",
    "viewCount",
    "source_batch",
}