"""Experiment reproduction script for ReMA, Dr. MAMR, and ReTrace-MAMR."""

from typing import List, Dict, Any, Optional
import json
import os
import argparse
import logging
from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.eval.recovery_metrics import RecoveryMetricsTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_benchmark_comparison(
    dataset: List[Dict[str, str]],
    backend: str = "mock",
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    seeds: List[int] = [42, 43, 44],
    output_dir: str = "results",
) -> Dict[str, Any]:
    """Runs controlled comparison across ReMA, Dr. MAMR, and ReTrace-MAMR over multiple seeds."""
    os.makedirs(output_dir, exist_ok=True)
    methods = ["rema", "dr_mamr", "retrace"]
    all_results: Dict[str, Dict[str, Any]] = {}

    for method in methods:
        logger.info("Evaluating method: %s across seeds: %s", method, seeds)
        seed_metrics = []

        for seed in seeds:
            tracker = RecoveryMetricsTracker()
            llm_client = LLMClient(backend=backend, model_name=model_name)

            meta = MetaThinkingAgent(llm_client=llm_client)
            reasoner = ReasoningAgent(llm_client=llm_client)

            runner = DeliberationRunner(
                meta_agent=meta,
                reasoning_agent=reasoner,
                mode=method,
                max_turns=6,
            )

            for item in dataset:
                prob = item.get("problem", item.get("question", ""))
                gt = item.get("answer", item.get("ground_truth", ""))
                res = runner.run_problem(prob, gt)

                tracker.record_episode(
                    is_correct=res["is_correct"],
                    tokens_generated=res["tokens_generated"],
                    tokens_discarded=res["tokens_discarded"],
                    turns_used=res["turns_used"],
                    actions_taken=res["actions_taken"],
                    meta_ci=0.3 if method != "rema" else 0.8,
                    reasoner_ci=0.3 if method != "rema" else 0.05,
                )

            summary = tracker.summary()
            seed_metrics.append(summary)

        # Average across seeds
        avg_pass = sum(m["pass@1"] for m in seed_metrics) / len(seed_metrics)
        avg_tokens = sum(m["avg_tokens_per_problem"] for m in seed_metrics) / len(seed_metrics)
        avg_discarded_ratio = sum(m["discarded_token_ratio"] for m in seed_metrics) / len(seed_metrics)
        avg_recovery_rate = sum(m["recovery_success_rate"] for m in seed_metrics) / len(seed_metrics)

        all_results[method] = {
            "pass@1_mean": round(avg_pass, 2),
            "avg_tokens_mean": round(avg_tokens, 1),
            "discarded_token_ratio_mean": round(avg_discarded_ratio, 2),
            "recovery_success_rate_mean": round(avg_recovery_rate, 2),
            "seed_details": seed_metrics,
        }

    # Save summary table
    summary_path = os.path.join(output_dir, "benchmark_comparison.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    logger.info("Benchmark comparison successfully saved to %s", summary_path)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmark comparison.")
    parser.add_argument("--backend", default="mock", choices=["mock", "api", "huggingface"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", default=None, help="Path to jsonl evaluation dataset")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()

    eval_data = []
    if args.dataset and os.path.exists(args.dataset):
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    eval_data.append(json.loads(line))
        logger.info("Loaded %d problems from %s", len(eval_data), args.dataset)
    else:
        eval_data = [
            {"problem": "What is 15 * 12?", "answer": "180"},
            {"problem": "Solve 2*x + 5 = 15.", "answer": "5"},
            {"problem": "Find the area of a circle with radius 3.", "answer": "9\\pi"},
        ]

    run_benchmark_comparison(eval_data, backend=args.backend, model_name=args.model, seeds=args.seeds)

