"""Dataset pre-download utility for PARAM Rudra (IIT Patna).

Run this script on a node with outbound internet access (e.g., login node or local machine)
to download and cache GSM8K and MATH-500 as standardized JSONL files so offline compute
nodes never fall back to tiny 3-row sample fixtures.

Usage:
    python scripts/download_datasets.py --target_dir data
"""

import argparse
import json
import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.data_loader import DatasetLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Dataset-Downloader")


def export_hf_split(
    dataset_name: str,
    config: str | None,
    split: str,
    out_path: str,
) -> int:
    """Downloads a Hugging Face split and saves validated DatasetRecords to JSONL."""
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets package is not installed in the active environment.")
        sys.exit(1)

    logger.info("Downloading '%s' (config=%s, split=%s)...", dataset_name, config, split)
    ds = load_dataset(dataset_name, config, split=split) if config else load_dataset(dataset_name, split=split)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for idx, item in enumerate(ds, start=1):
            rec = DatasetLoader.validate_record(dict(item), idx)
            if rec is not None:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                count += 1
    logger.info("[OK] Saved %d validated records to %s", count, out_path)
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-download GSM8K and MATH-500 JSONL caches")
    parser.add_argument("--target_dir", type=str, default=os.path.join(BASE_DIR, "data"))
    parser.add_argument("--include_gsm8k_train", action="store_true", help="Also download GSM8K train split")
    args = parser.parse_args()

    export_hf_split("openai/gsm8k", "main", "test", os.path.join(args.target_dir, "gsm8k_test.jsonl"))
    if args.include_gsm8k_train:
        export_hf_split("openai/gsm8k", "main", "train", os.path.join(args.target_dir, "gsm8k_train.jsonl"))
    export_hf_split("HuggingFaceH4/MATH-500", None, "test", os.path.join(args.target_dir, "math500_test.jsonl"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
