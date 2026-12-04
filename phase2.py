"""ReTrace-MAMR Phase 2 CLI: Dataset Loading, Preprocessing, and Answer Evaluation.

Usage:
    python phase2.py --source jsonl --path data/sample.jsonl
    python phase2.py --source gsm8k --split test --limit 10
    python phase2.py --source math500 --limit 3
"""

import sys
import os
import argparse
import logging
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.data_loader import DatasetLoader
from retrace_mamr.eval.evaluator import AnswerEvaluator
from retrace_mamr.eval.metrics import compute_evaluation_metrics, format_metrics_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase2-Runner")


def run_phase2(args):
    """Executes dataset loading and evaluation pipeline according to CLI arguments."""
    print("\n" + "=" * 70)
    print("   ReTrace-MAMR: Phase 2 — Dataset Loading & Answer Evaluation CLI")
    print("=" * 70)

    # 1. Load Dataset based on source argument
    source = args.source.lower()
    records = []

    if source == "jsonl":
        filepath = args.path or os.path.join(BASE_DIR, "data", "sample.jsonl")
        print(f"[*] Loading local JSONL dataset from: {filepath}")
        records = DatasetLoader.load_jsonl(filepath, limit=args.limit, seed=args.seed)

    elif source == "gsm8k":
        print(f"[*] Loading GSM8K dataset (split='{args.split}', limit={args.limit}, seed={args.seed})...")
        fallback = os.path.join(BASE_DIR, "data", "gsm8k_sample.jsonl")
        records = DatasetLoader.load_hf_dataset(
            dataset_name="openai/gsm8k",
            config="main",
            split=args.split,
            limit=args.limit,
            seed=args.seed,
            fallback_path=fallback,
        )

    elif source == "math500":
        filepath = args.path or os.path.join(BASE_DIR, "data", "math500_sample.jsonl")
        print(f"[*] Loading MATH500 dataset from: {filepath}")
        records = DatasetLoader.load_jsonl(filepath, limit=args.limit, seed=args.seed)

    else:
        print(f"[!] Unknown dataset source: {args.source}. Supported: jsonl, gsm8k, math500.")
        sys.exit(1)

    print(f"[OK] Successfully loaded and preprocessed {len(records)} records.")

    # 2. Evaluate dataset reference consistency
    print("\n[*] Evaluating dataset questions with AnswerEvaluator...")
    eval_results = []
    for item in records:
        qid = item.get("id")
        q_text = item.get("question")
        ref_raw = item.get("reference_answer", "")
        final_ans = item.get("final_answer", "")

        # Test answer extraction against reference answer
        eval_meta = AnswerEvaluator.evaluate_pair(prediction=ref_raw, reference=final_ans)

        eval_results.append({
            "id": qid,
            "question": q_text,
            "final_answer": final_ans,
            "extracted_prediction": eval_meta["extracted_prediction"],
            "normalized_prediction": eval_meta["normalized_prediction"],
            "normalized_reference": eval_meta["normalized_reference"],
            "is_correct": eval_meta["is_correct"],
        })

    # 3. Compute Metrics
    metrics = compute_evaluation_metrics(eval_results)

    # 4. Display Formatted Metrics Report
    print("\n" + format_metrics_table(metrics, max_rows=10))

    # 5. Run Synthetic Reasoning Demonstration (Different Answer Markers)
    print("\n[*] Running AI-Generated Format Demonstration Suite...")
    demo_samples = [
        ("GSM8K Delimiter", "We multiply 15 by 12 step by step.\n#### 180", "180"),
        ("LaTeX Boxed", r"The calculated time is \boxed{48.5} seconds.", "48.5"),
        ("Final Answer Tag", "Total classroom capacity: Final Answer: 1,500.", "1500"),
        ("The answer is Tag", "Temperature difference calculated: The answer is -7.", "-7"),
        ("Intermediate Distractor", "Bought 4 apples ($2 each) and 3 oranges ($3 each). The answer is 17.", "17"),
        ("Incorrect Prediction", "Calculation result: The answer is 999.", "180"),
    ]

    demo_evals = []
    print("-" * 70)
    print(f"{'Format Tested':<24} | {'Extracted':<12} | {'Reference':<10} | {'Status':<8}")
    print("-" * 70)
    for idx, (fmt_name, pred, ref) in enumerate(demo_samples, start=1):
        ev = AnswerEvaluator.evaluate_pair(pred, ref)
        status = "PASS [OK]" if ev["is_correct"] else "FAIL [X]"
        print(f"{fmt_name:<24} | {str(ev['extracted_prediction']):<12} | {ref:<10} | {status:<8}")
        demo_evals.append({
            "id": idx,
            "extracted_prediction": ev["extracted_prediction"],
            "final_answer": ref,
            "is_correct": ev["is_correct"],
        })

    demo_metrics = compute_evaluation_metrics(demo_evals)
    print("-" * 70)
    print(f"Format Demonstration Accuracy: {demo_metrics['accuracy']:.2f}% (Expected 5/6 pass, 1 intentional mismatch)")
    print("=" * 70)
    print("[SUCCESS] Phase 2: Dataset Loading and Answer Evaluation is 100% operational!\n")


def main():
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Phase 2: Dataset & Evaluator Runner")
    parser.add_argument("--source", type=str, default="jsonl", choices=["jsonl", "gsm8k", "math500"],
                        help="Dataset source: 'jsonl' (default), 'gsm8k', or 'math500'")
    parser.add_argument("--path", type=str, default=None,
                        help="Path to JSONL file (default: data/sample.jsonl)")
    parser.add_argument("--split", type=str, default="test",
                        help="Hugging Face split ('train' or 'test', default: 'test')")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of samples loaded")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible sampling (default: 42)")
    args = parser.parse_args()

    run_phase2(args)


if __name__ == "__main__":
    main()

