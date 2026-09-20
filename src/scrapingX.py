import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "batches"
METADATA_DIR = PROJECT_ROOT / "data" / "raw" / "metadata"
MANIFEST_PATH = METADATA_DIR / "scraping_manifest.csv"
MANIFEST_COLUMNS = (
    "batch",
    "query",
    "max_items",
    "actual_items",
    "run_id",
    "scraped_at",
)
ACTOR_ID = "CJdippxWmn9uRfooo"


@dataclass(frozen=True)
class Batch:
    name: str
    query: str
    max_items: int
    lang: str = "in"


def _mindfulness_batches() -> list[Batch]:
    batches = []
    for day in range(13, 19):
        next_day = day + 1
        batches.append(
            Batch(
                name=f"mindfulness_{day}",
                query=(
                    '("Maudy Ayunda" OR @maudyayunda) mindfulness '
                    f"since:2026-09-{day:02d} until:2026-09-{next_day:02d} "
                    "-is:retweet"
                ),
                max_items=200,
            )
        )
    return batches


BATCHES = [
    *_mindfulness_batches(),
    Batch(
        name="tone_deaf",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) '
            '("tone deaf" OR "tone-deaf") '
            "since:2026-09-13 until:2026-09-19 -is:retweet"
        ),
        max_items=550,
    ),
    Batch(
        name="privilege",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) '
            "(privilege OR priviledge OR privilese) "
            "since:2026-09-13 until:2026-09-19 -is:retweet"
        ),
        max_items=400,
    ),
    Batch(
        name="napak_tanah",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) '
            '("napak tanah" OR "tidak napak tanah") '
            "since:2026-09-13 until:2026-09-19 -is:retweet"
        ),
        max_items=300,
    ),
    Batch(
        name="nirempati",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) '
            '(nirempati OR "nir empati" OR "tidak berempati" OR "kurang empati") '
            "since:2026-09-13 until:2026-09-19 -is:retweet"
        ),
        max_items=250,
    ),
    Batch(
        name="minta_maaf",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) '
            '("minta maaf" OR klarifikasi OR "permintaan maaf") '
            "since:2026-09-13 until:2026-09-19 -is:retweet"
        ),
        max_items=300,
    ),
    Batch(
        name="mindfulness_preblast",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) mindfulness '
            "since:2026-08-21 until:2026-09-13 -is:retweet"
        ),
        max_items=300,
    ),
    Batch(
        name="mindfulness_19_20",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) mindfulness '
            "since:2026-09-19 until:2026-09-21 -is:retweet"
        ),
        max_items=300,
    ),
    Batch(
        name="minta_maaf_ext",
        query=(
            '("Maudy Ayunda" OR @maudyayunda) '
            '("minta maaf" OR klarifikasi OR "permintaan maaf") '
            "since:2026-09-19 until:2026-09-21 -is:retweet"
        ),
        max_items=200,
    ),
    Batch(
        name="maudy_short",
        query=(
            '(Maudy OR "mbak maudy" OR @maudyayunda) '
            '(mindfulness OR "bad news") '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=500,
    ),
    Batch(
        name="video_title_strict",
        query=(
            '("mindfulness ala maudy" OR "mindfulness ala Maudy Ayunda") '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=300,
        lang="",
    ),
    Batch(
        name="video_title_context",
        query=(
            '("mindfulness in the age of bad news") '
            '(maudy OR ayunda OR video OR klarifikasi OR "minta maaf" '
            'OR privilege OR "tone deaf" OR "napak tanah" OR nirempati '
            'OR empati OR peka OR sensitif OR buku OR literasi OR berita '
            'OR karhutla OR kekeringan) '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=300,
        lang="",
    ),
    Batch(
        name="no_name_issue",
        query=(
            'mindfulness ("napak tanah" OR "tone deaf" OR privilege OR '
            'nirempati OR "buku mahal") '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=300,
        lang="",
    ),
    Batch(
        name="buku_akses",
        query=(
            '(Maudy OR @maudyayunda) '
            '("buku mahal" OR "baca buku" OR "beli buku" OR '
            '"minat baca" OR literasi) '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=400,
    ),
    Batch(
        name="tidak_peka_id",
        query=(
            '(Maudy OR @maudyayunda) '
            '("tidak peka" OR "kurang peka" OR "tidak sensitif" OR '
            '"kurang sensitif" OR "tidak empati") '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=300,
    ),
    Batch(
        name="berita_buruk",
        query=(
            '(Maudy OR @maudyayunda) '
            '("bad news" OR "berita buruk" OR berita) '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=300,
    ),
    Batch(
        name="elit",
        query=(
            '(Maudy OR @maudyayunda) '
            '(elit OR elite OR "orang kaya" OR "kalangan atas" OR membumi) '
            "since:2026-09-13 until:2026-09-21 -is:retweet"
        ),
        max_items=300,
    ),
]

BATCH_BY_NAME = {batch.name: batch for batch in BATCHES}


def build_run_input(batch: Batch) -> dict:
    """Build the Apify Actor input for one independently runnable batch."""
    run_input = {
        "filter:blue_verified": False,
        "filter:consumer_video": False,
        "filter:has_engagement": False,
        "filter:hashtags": False,
        "filter:images": False,
        "filter:links": False,
        "filter:media": False,
        "filter:mentions": False,
        "filter:native_video": False,
        "filter:nativeretweets": False,
        "filter:news": False,
        "filter:pro_video": False,
        "filter:quote": False,
        "filter:replies": False,
        "filter:safe": False,
        "filter:spaces": False,
        "filter:twimg": False,
        "filter:videos": False,
        "filter:vine": False,
        "include:nativeretweets": False,
        "maxItems": batch.max_items,
        "searchTerms": [batch.query],
    }
    if batch.lang:
        run_input["lang"] = batch.lang
    return run_input


def build_dataframe(items: list[dict], batch_name: str):
    """Create an output frame while preserving all original Actor columns."""
    import pandas as pd

    frame = pd.DataFrame(items)
    if "source_batch" in frame.columns:
        raise ValueError(
            "The Apify payload already contains the 'source_batch' column; "
            "saving was canceled to prevent an overwrite."
        )
    frame["source_batch"] = batch_name
    return frame


def write_batch_output(
    items: list[dict], batch: Batch, output_dir: Path = OUTPUT_DIR
) -> Path:
    """Write one batch CSV and keep an empty result as a header-only file."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{batch.name}.csv"
        build_dataframe(items, batch.name).to_csv(output_path, index=False)
        return output_path
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed to save the CSV for batch '{batch.name}': {exc}"
        ) from exc


def append_manifest(
    batch: Batch,
    actual_items: int,
    run_id: str,
    manifest_path: Path = MANIFEST_PATH,
    scraped_at: str | None = None,
) -> Path:
    """Append one successful batch record to the scraping manifest."""
    timestamp = scraped_at or datetime.now(timezone.utc).isoformat()
    try:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        has_content = manifest_path.exists() and manifest_path.stat().st_size > 0
        with manifest_path.open("a", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_COLUMNS)
            if not has_content:
                writer.writeheader()
            writer.writerow(
                {
                    "batch": batch.name,
                    "query": batch.query,
                    "max_items": batch.max_items,
                    "actual_items": actual_items,
                    "run_id": run_id,
                    "scraped_at": timestamp,
                }
            )
        return manifest_path
    except Exception as exc:
        raise RuntimeError(f"Failed to save the scraping manifest: {exc}") from exc


def fetch_batch_data(
    client, batch: Batch, reuse_run_id: str | None = None
) -> tuple[list[dict], str]:
    """Fetch one batch and return its items together with the Apify run ID."""
    if reuse_run_id:
        print(f"Fetching the dataset from an existing run: {reuse_run_id}")
        try:
            dataset_client = client.run(reuse_run_id).dataset()
            items = list(dataset_client.iterate_items())
        except Exception as exc:
            raise RuntimeError(
                f"Failed to fetch the dataset from run '{reuse_run_id}' "
                f"for batch '{batch.name}': {exc}"
            ) from exc
        return items, reuse_run_id

    print(f"Running batch: {batch.name}")
    try:
        run = client.actor(ACTOR_ID).call(run_input=build_run_input(batch))
        if run is None:
            raise RuntimeError("The Actor call returned None")
        run_id = str(run.id)
        items = list(client.dataset(run.default_dataset_id).iterate_items())
        return items, run_id
    except Exception as exc:
        raise RuntimeError(
            f"Failed to run the Actor for batch '{batch.name}': {exc}"
        ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape one X data batch for the Maudy Ayunda issue."
    )
    parser.add_argument(
        "--batch",
        choices=sorted(BATCH_BY_NAME),
        help="Name of the batch to run.",
    )
    parser.add_argument(
        "--list-batches",
        action="store_true",
        help="List all batches without calling Apify.",
    )
    parser.add_argument(
        "--reuse-run-id",
        help="Use a dataset from an existing Apify run instead of creating a new one.",
    )
    return parser.parse_args()


def print_batches() -> None:
    for batch in BATCHES:
        print(f"{batch.name}: maxItems={batch.max_items} | {batch.query}")


def run_batch(batch: Batch, reuse_run_id: str | None = None) -> Path:
    from dotenv import load_dotenv
    from apify_client import ApifyClient

    load_dotenv()
    token = os.getenv("APIFY_API_TOKEN")
    if not token:
        raise RuntimeError("APIFY_API_TOKEN is not set in .env.")

    client = ApifyClient(token)
    items, run_id = fetch_batch_data(client, batch, reuse_run_id=reuse_run_id)
    if not items:
        print(
            f"WARNING: Batch '{batch.name}' returned 0 items "
            f"(run_id={run_id})."
        )

    output_path = write_batch_output(items, batch)
    append_manifest(batch, len(items), run_id)
    print(f"Saved to {output_path} ({len(items)} rows)")
    return output_path


def main() -> int:
    args = parse_args()
    if args.list_batches:
        print_batches()
        return 0
    if not args.batch:
        raise SystemExit("Use --list-batches or specify --batch <name>.")

    run_batch(BATCH_BY_NAME[args.batch], reuse_run_id=args.reuse_run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
