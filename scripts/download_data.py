"""Download Amazon Reviews 2023 Electronics subset from HuggingFace."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

REPO_ID = "McAuley-Lab/Amazon-Reviews-2023"

# Target filenames for the Electronics subset
REVIEW_FILE = "raw/review_categories/Electronics.jsonl"
META_FILE = "raw/meta_categories/Electronics.jsonl"


def download_amazon_reviews(cache_dir: str = "data/raw") -> None:
    """Download Electronics review and metadata files using huggingface_hub.

    Args:
        cache_dir: Local directory to store the downloaded files.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    logger.info("Listing files in repo: %s", REPO_ID)
    try:
        repo_files = list_repo_files(REPO_ID, repo_type="dataset")
        electronics_files = [f for f in repo_files if "Electronics" in f]
        logger.info(
            "Found %d Electronics-related files: %s",
            len(electronics_files),
            electronics_files[:10],
        )
    except Exception as e:
        logger.warning("Could not list repo files: %s", e)
        electronics_files = []

    # Determine which files to download
    files_to_download: list[str] = []

    if REVIEW_FILE in electronics_files:
        files_to_download.append(REVIEW_FILE)
    else:
        # Try alternative paths
        review_candidates = [
            f for f in electronics_files
            if "review" in f.lower() and "electronics" in f.lower() and f.endswith(".jsonl")
        ]
        if review_candidates:
            files_to_download.append(review_candidates[0])
        else:
            logger.warning("Could not find review file; will try default path")
            files_to_download.append(REVIEW_FILE)

    if META_FILE in electronics_files:
        files_to_download.append(META_FILE)
    else:
        meta_candidates = [
            f for f in electronics_files
            if "meta" in f.lower() and "electronics" in f.lower() and f.endswith(".jsonl")
        ]
        if meta_candidates:
            files_to_download.append(meta_candidates[0])
        else:
            logger.warning("Could not find meta file; will try default path")
            files_to_download.append(META_FILE)

    for filename in files_to_download:
        logger.info("Downloading: %s", filename)
        try:
            downloaded_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                repo_type="dataset",
                local_dir=str(cache_path),
            )
            logger.info("Downloaded to: %s", downloaded_path)
        except Exception as e:
            logger.error("Failed to download %s: %s", filename, e)
            raise

    logger.info("All downloads complete. Files saved to: %s", cache_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Amazon Reviews 2023 Electronics data from HuggingFace"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data/raw",
        help="Directory to store downloaded files (default: data/raw)",
    )
    args = parser.parse_args()

    download_amazon_reviews(cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
