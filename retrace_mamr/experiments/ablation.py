"""Ablation studies for ReTrace-MAMR components (Table 24 of Research Guide)."""

from typing import List, Dict, Any
import json
import os
import logging
from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.eval.recovery_metrics import RecoveryMetricsTracker

logger = logging.getLogger(__name__)


def run_ablation_suite(
    dataset: List[Dict[str, str]],
    backend: str = "mock",
    output_dir: str = "results/ablations",
) -> Dict[str, Any]:
    """Evaluates component contributions as specified in Guide Section 24."""
    os.makedirs(output_dir, exist_ok=True)

    ablations = [
        {"name": "full_retrace", "k": 3, "eta": 0.05, "use_verifier": True, "w_ci": 0.35, "w_diag": 0.10},
        {"name": "w_o_verification", "k": 3, "eta": 0.05, "use_verifier": False, "w_ci": 0.35, "w_diag": 0.10},
        {"name": "w_o_causal_feature", "k": 3, "eta": 0.05, "use_verifier": True, "w_ci": 0.0, "w_diag": 0.10},
        {"name": "w_o_disagreement", "k": 3, "eta": 0.05, "use_verifier": True, "w_ci": 0.35, "w_diag": 0.0},
        {"name": "memory_k_1", "k": 1, "eta": 0.05, "use_verifier": True, "w_ci": 0.35, "w_diag": 0.10},
        {"name": "memory_k_5", "k": 5, "eta": 0.05, "use_verifier": True, "w_ci": 0.35, "w_diag": 0.10},
        {"name": "w_o_token_cost", "k": 3, "eta": 0.0, "use_verifier": True, "w_ci": 0.35, "w_diag": 0.10},
    ]

    ablation_results = {}

    for cfg in ablations:
        name = cfg["name"]
        logger.info("Running ablation variant: %s", name)
        tracker = RecoveryMetricsTracker()
        client = LLMClient(backend=backend)
        meta = MetaThinkingAgent(client)
        reasoner = ReasoningAgent(client)

        runner = DeliberationRunner(
            meta_agent=meta,
            reasoning_agent=reasoner,
            mode="retrace",
            checkpoint_window_k=cfg["k"],
        )

        # Apply ablation settings to runner
        runner.buffer.w_influence = cfg["w_ci"]
        runner.buffer.w_disagreement = cfg["w_diag"]
        if not cfg["use_verifier"]:
            # Bypass verifier: make everything eligible
            runner.verifier.verify_turn = lambda *args, **kwargs: {
                "verification_passed": True,
                "confidence_estimate": 0.8,
                "is_rollback_eligible": True,
                "flags": {},
                "equation_checks": [],
            }

        for item in dataset:
            prob = item.get("problem", "")
            gt = item.get("answer", "")
            res = runner.run_problem(prob, gt)
            tracker.record_episode(
                is_correct=res["is_correct"],
                tokens_generated=res["tokens_generated"],
                tokens_discarded=res["tokens_discarded"],
                turns_used=res["turns_used"],
                actions_taken=res["actions_taken"],
            )

        ablation_results[name] = tracker.summary()

    summary_file = os.path.join(output_dir, "ablation_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(ablation_results, f, indent=2)

    logger.info("Ablation study saved to %s", summary_file)
    return ablation_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run ReTrace-MAMR Ablation Suite")
    parser.add_argument("--backend", default="mock", choices=["mock", "api", "huggingface"])
    parser.add_argument("--dataset", default=None, help="Path to jsonl evaluation dataset")
    args = parser.parse_args()

    eval_data = []
    if args.dataset and os.path.exists(args.dataset):
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    eval_data.append(json.loads(line))
    else:
        eval_data = [
            {"problem": "Calculate 25 * 25.", "answer": "625"},
            {"problem": "Solve 3*x - 9 = 0.", "answer": "3"},
        ]

    run_ablation_suite(eval_data, backend=args.backend)

