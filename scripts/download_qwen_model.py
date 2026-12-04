"""Model pre-download utility for PARAM Rudra (IIT Patna).

Run this script on a node with outbound internet access (e.g., login node or data-transfer node)
to download and cache Qwen2.5-3B-Instruct into local persistent storage.
Compute nodes without direct internet access can then load the weights locally.

Usage:
    python scripts/download_qwen_model.py --target_dir /scratch/$USER/models/Qwen2.5-3B-Instruct
"""

import os
import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Model-Downloader")


def download_model(model_name: str, target_dir: str):
    """Downloads tokenizer and model weights to a target directory."""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
    except ImportError:
        logger.error("transformers or torch not installed in the active environment.")
        sys.exit(1)

    logger.info("Starting download of '%s' to '%s'...", model_name, target_dir)
    os.makedirs(target_dir, exist_ok=True)

    # 1. Download Tokenizer
    logger.info("Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    tokenizer.save_pretrained(target_dir)
    logger.info("[OK] Tokenizer saved successfully.")

    # 2. Download Model Weights
    logger.info("Downloading model weights in bfloat16...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.save_pretrained(target_dir)
    logger.info("[OK] Model weights saved successfully to '%s'.", target_dir)
    logger.info("To use offline on compute nodes, run:")
    logger.info("  python phase3.py --mode single --model_name %s --local_files_only --backend huggingface --device cuda", target_dir)


def main():
    parser = argparse.ArgumentParser(description="Download Qwen2.5-3B-Instruct for PARAM Rudra")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Hugging Face model identifier",
    )
    parser.add_argument(
        "--target_dir",
        type=str,
        default=os.path.expanduser("~/models/Qwen2.5-3B-Instruct"),
        help="Target local directory to save model and tokenizer",
    )
    args = parser.parse_args()
    download_model(args.model_name, args.target_dir)


if __name__ == "__main__":
    main()

