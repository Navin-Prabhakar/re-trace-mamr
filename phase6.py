"""ReTrace-MAMR Phase 6 CLI: Heuristic Selective Recovery & End-to-End Rollback MVP.

Usage:
    # Local Windows CPU test (mock mode):
    python phase6.py --mode demo
    python phase6.py --mode eval --num_questions 3 --backend mock

    # PARAM Rudra A100 GPU integration test (via SLURM):
    python phase6.py --mode eval --num_questions 3 --backend huggingface --device cuda
"""

import sys
import os
import json
import argparse
import logging
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline
from retrace_mamr.data_loader import DatasetLoader
from retrace_mamr.eval.metrics import compute_evaluation_metrics, format_metrics_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase6-Recovery")


def load_recovery_config(config_path: str) -> dict:
    defaults = {
        "controller_type": "heuristic",
        "baseline_mode": "heuristic",
        "max_turns": 4,
        "token_budget": 4096,
        "max_actions_per_problem": 5,
        "max_restarts": 2,
        "thresholds": {"disagreement_warning": 0.50, "disagreement_high": 0.80, "causal_drop_warning": -0.20},
        "rollback": {"default_window": 3, "allow_unverified_checkpoints": False},
        "revision": {"max_consecutive_revisions": 2},
        "logging": {"log_dir": os.path.join(BASE_DIR, "results", "phase6")},
    }
    if os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            cfg = raw.get("recovery", {})
            defaults.update(cfg)
        except Exception as e:
            logger.warning("Could not parse %s (%s); using defaults.", config_path, e)
    return defaults


def run_demo(args, rec_cfg: dict):
    """Demonstrates a full Phase 6 selective rollback & recovery trajectory using mock responses."""
    client = LLMClient(backend="mock")
    # Turn 1: Valid intermediate checkpoint (15 * 10 = 150)
    client.register_mock_response("meta-think agent", "Step 1: compute 15 * 10 = 150.")
    client.register_mock_response("Execute your reasoning step:", "15 * 10 = 150\n#### 150")
    # Turn 2: Contaminated arithmetic error -> triggers ROLLBACK_1
    client.register_mock_response("meta-think agent", "Step 2: now multiply 15 * 2 and add.")
    client.register_mock_response("Execute your reasoning step:", "15 * 2 = 999\n150 + 999 = 1149\n#### 1149")
    # Turn 3: Resumed from restored checkpoint -> produces correct answer 180 -> FINISH
    client.register_mock_response("meta-think agent", "Step 3: complete from verified checkpoint. [FINISH]")
    client.register_mock_response("Execute your reasoning step:", "15 * 2 = 30\n150 + 30 = 180\n\\boxed{180}")

    log_dir = args.output_dir or rec_cfg["logging"]["log_dir"]
    pipeline = TwoAgentPipeline(client=client, enable_memory=True, enable_verification=True, memory_k=3)
    res = pipeline.solve_problem_with_recovery(
        question="What is 15 multiplied by 12?",
        question_id="demo_rb_1",
        reference_answer="180",
        final_answer="180",
        max_turns=4,
        baseline_mode=args.baseline_mode or rec_cfg["baseline_mode"],
        recovery_config=rec_cfg,
        log_dir=log_dir,
    )

    print("\n" + "=" * 72)
    print("   ReTrace-MAMR Phase 6: Selective Rollback Demonstration (Mock)")
    print("=" * 72)
    for step in res["turn_history"]:
        print(
            f" Turn {step['turn']} | cp={step['checkpoint_id']} | status={step['verification_status']:<7} "
            f"| action={step['action']:<12} | exec={step['execution_status']}"
        )
    print("-" * 72)
    print(f" Final Extracted Answer : {res['extracted_answer']} (Correct={res['is_correct']})")
    print(f" Total Tokens / Discarded: {res['total_tokens']} / {res['discarded_tokens']}")
    print(f" Recovery Actions Taken : {res['recovery_action_count']}")
    print("=" * 72 + "\n")


def run_eval(args, rec_cfg: dict):
    """Runs Phase 6 end-to-end heuristic recovery across N benchmark questions."""
    k_val = args.k or rec_cfg["rollback"]["default_window"]
    mode = args.baseline_mode or rec_cfg["baseline_mode"]
    log_dir = args.output_dir or rec_cfg["logging"]["log_dir"]

    if args.dataset == "sample":
        records = DatasetLoader.load_jsonl(
            os.path.join(BASE_DIR, "data", "sample.jsonl"),
            limit=args.num_questions,
            seed=args.seed,
        )
    else:
        records = DatasetLoader.load_hf_dataset(
            dataset_name="openai/gsm8k",
            split="test",
            limit=args.num_questions,
            seed=args.seed,
            fallback_path=os.path.join(BASE_DIR, "data", "gsm8k_sample.jsonl"),
        )

    pipeline = TwoAgentPipeline(
        backend=args.backend,
        model_name=args.model_name,
        device=args.device,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        enable_memory=True,
        enable_verification=True,
        memory_k=k_val,
    )

    results = []
    for rec in records:
        res = pipeline.solve_problem_with_recovery(
            question=rec["question"],
            question_id=rec["id"],
            reference_answer=rec["reference_answer"],
            final_answer=rec["final_answer"],
            max_turns=args.max_turns or rec_cfg["max_turns"],
            token_budget=rec_cfg["token_budget"],
            baseline_mode=mode,
            recovery_config=rec_cfg,
            log_dir=log_dir,
        )
        results.append(res)

    metrics = compute_evaluation_metrics(results)
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = os.path.join(log_dir, f"phase6_{mode}_k{k_val}_{len(results)}q_{ts}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"timestamp": ts, "baseline_mode": mode, "k": k_val, "metrics": metrics, "results": results}, f, indent=2)

    print("\n" + format_metrics_table(metrics, max_rows=len(results)))
    print(f" Baseline Mode          : {mode} (K={k_val})")
    print(f" Total Recovery Actions : {sum(r['recovery_action_count'] for r in results)}")
    print(f" Total Discarded Tokens : {sum(r['discarded_tokens'] for r in results)}")
    print(f" Results Saved to       : {out_file}")
    print("=" * 72 + "\n")


def main():
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Phase 6: Heuristic Recovery MVP CLI")
    parser.add_argument("--config", type=str, default=os.path.join(BASE_DIR, "configs", "recovery_config.yaml"))
    parser.add_argument("--mode", type=str, default="demo", choices=["demo", "eval"])
    parser.add_argument("--baseline_mode", type=str, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--max_turns", type=int, default=None)
    parser.add_argument("--backend", type=str, default="mock", choices=["mock", "huggingface", "api"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--dataset", type=str, default="sample", choices=["sample", "gsm8k"])
    parser.add_argument("--num_questions", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    rec_cfg = load_recovery_config(args.config)
    if args.mode == "demo":
        run_demo(args, rec_cfg)
    else:
        run_eval(args, rec_cfg)


if __name__ == "__main__":
    main()
