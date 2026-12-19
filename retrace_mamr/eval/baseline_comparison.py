"""Phase 9: Fair baseline & learned-controller comparison runner."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline
from retrace_mamr.eval.agent_behavior_metrics import compute_agent_behavior_metrics
from retrace_mamr.eval.efficiency_metrics import compute_efficiency_metrics
from retrace_mamr.eval.recovery_metrics import compute_phase9_recovery_metrics
from retrace_mamr.eval.result_validation import validate_experiment_records
from retrace_mamr.eval.statistical_analysis import (
    aggregate_seed_metrics,
    paired_comparison_test,
)


def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy, and Torch/CUDA RNGs deterministically."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


class BaselineComparisonRunner:
    """Runs comparable methods on identical datasets, budgets, and seeds."""

    def __init__(
        self,
        model_name: str,
        backend: str = "mock",
        device: str = "cpu",
        local_files_only: bool = False,
        cache_dir: Optional[str] = None,
        max_turns: int = 4,
        token_budget: int = 4096,
        memory_k: int = 3,
        max_actions_per_problem: int = 5,
        max_restarts: int = 2,
    ):
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.local_files_only = local_files_only
        self.cache_dir = cache_dir
        self.max_turns = max_turns
        self.token_budget = token_budget
        self.memory_k = memory_k
        self.max_actions_per_problem = max_actions_per_problem
        self.max_restarts = max_restarts
        self._shared_client: Optional[LLMClient] = None

    def _get_client(self) -> LLMClient:
        if self._shared_client is None:
            self._shared_client = LLMClient(
                backend=self.backend,
                model_name=self.model_name,
                device=self.device,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
        return self._shared_client

    def run_comparison(
        self,
        dataset_name: str,
        records: List[Dict[str, Any]],
        methods: List[str],
        seeds: List[int],
        output_dir: str | Path,
        learned_controller_dir: Optional[str | Path] = None,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        out_root = Path(output_dir)
        raw_dir = out_root / "raw" / dataset_name
        raw_dir.mkdir(parents=True, exist_ok=True)

        learned_controller = None
        learned_status = "NOT_EVALUATED"
        if "learned_controller" in methods and learned_controller_dir:
            ckpt_path = Path(learned_controller_dir)
            if (ckpt_path / "model.pt").exists() and (ckpt_path / "controller_metadata.json").exists():
                from retrace_mamr.recovery.learned_controller import LearnedRecoveryController
                learned_controller = LearnedRecoveryController.load_checkpoint(ckpt_path, device="cpu")
                learned_status = f"LOADED:{ckpt_path}"
            else:
                learned_status = f"NOT_FOUND:{ckpt_path}"

        pipeline: Optional[TwoAgentPipeline] = None

        rec_cfg = {
            "max_actions_per_problem": self.max_actions_per_problem,
            "max_restarts": self.max_restarts,
            "rollback": {"default_window": self.memory_k, "allow_unverified_checkpoints": False},
        }

        per_method_seeds: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
        per_method_binary_by_seed: Dict[str, Dict[int, List[float]]] = {m: {} for m in methods}
        incomplete_methods: Dict[str, str] = {}

        for method in methods:
            if method == "learned_controller" and learned_controller is None:
                incomplete_methods[method] = (
                    f"NOT EVALUATED: Phase 8 controller checkpoint unavailable ({learned_status})."
                )
                continue

            for seed in seeds:
                raw_file = raw_dir / f"{method}_seed{seed}.json"
                if raw_file.exists() and not overwrite:
                    payload = json.loads(raw_file.read_text(encoding="utf-8"))
                    results = payload["results"]
                else:
                    if pipeline is None:
                        pipeline = TwoAgentPipeline(
                            client=self._get_client(),
                            enable_memory=True,
                            enable_verification=True,
                            memory_k=self.memory_k,
                        )
                    seed_everything(seed)
                    results = []
                    for idx, rec in enumerate(records, start=1):
                        qid = rec.get("id", idx)
                        q_text = rec.get("question") or rec.get("problem", "")
                        ref_ans = rec.get("reference_answer") or rec.get("answer", "")
                        fin_ans = rec.get("final_answer", "")
                        res = pipeline.solve_problem_with_recovery(
                            question=q_text,
                            question_id=qid,
                            reference_answer=ref_ans,
                            final_answer=fin_ans,
                            max_turns=self.max_turns,
                            token_budget=self.token_budget,
                            baseline_mode=method,
                            recovery_config=rec_cfg,
                            log_dir=str(raw_dir / f"logs_{method}_s{seed}"),
                            learned_controller=learned_controller if method == "learned_controller" else None,
                        )
                        results.append(res)

                    is_ok, val_errs = validate_experiment_records(results, expected_count=len(records))
                    payload = {
                        "dataset": dataset_name,
                        "method": method,
                        "seed": seed,
                        "model_name": self.model_name,
                        "backend": self.backend,
                        "validation_passed": is_ok,
                        "validation_errors": val_errs,
                        "results": results,
                    }
                    raw_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

                rec_metrics = compute_phase9_recovery_metrics(results)
                eff_metrics = compute_efficiency_metrics(results)
                beh_metrics = compute_agent_behavior_metrics(results)
                combined = {
                    "seed": seed,
                    "recovery": rec_metrics,
                    "efficiency": eff_metrics,
                    "behavior": beh_metrics,
                }
                per_method_seeds[method].append(combined)
                per_method_binary_by_seed[method][seed] = [
                    1.0 if r.get("is_correct") else 0.0 for r in results
                ]

        aggregated: Dict[str, Any] = {}
        for method, seed_runs in per_method_seeds.items():
            if not seed_runs:
                continue
            aggregated[method] = {
                "num_seeds": len(seed_runs),
                "pass_at_1": aggregate_seed_metrics([s["recovery"]["pass_at_1"] for s in seed_runs]),
                "recovery_success_rate": aggregate_seed_metrics(
                    [s["recovery"]["recovery_success_rate"] for s in seed_runs]
                ),
                "avg_tokens_per_problem": aggregate_seed_metrics(
                    [s["efficiency"]["avg_tokens_per_problem"] for s in seed_runs]
                ),
                "avg_discarded_token_ratio": aggregate_seed_metrics(
                    [s["efficiency"]["avg_discarded_token_ratio"] for s in seed_runs]
                ),
                "full_restart_count": aggregate_seed_metrics(
                    [float(s["recovery"]["full_restart_count"]) for s in seed_runs]
                ),
                "rollback_count": aggregate_seed_metrics(
                    [float(s["recovery"]["rollback_count"]) for s in seed_runs]
                ),
                "invalid_rollback_rate": aggregate_seed_metrics(
                    [s["recovery"]["invalid_rollback_rate"] for s in seed_runs]
                ),
                "seed_runs": seed_runs,
            }

        paired_tests: Dict[str, Any] = {}
        if "full_restart" in per_method_binary_by_seed and "heuristic" in per_method_binary_by_seed:
            first_seed = seeds[0]
            if (
                first_seed in per_method_binary_by_seed["full_restart"]
                and first_seed in per_method_binary_by_seed["heuristic"]
            ):
                paired_tests["full_restart_vs_heuristic_seed0"] = paired_comparison_test(
                    per_method_binary_by_seed["full_restart"][first_seed],
                    per_method_binary_by_seed["heuristic"][first_seed],
                )

        summary = {
            "dataset": dataset_name,
            "num_problems": len(records),
            "seeds": list(seeds),
            "model_name": self.model_name,
            "backend": self.backend,
            "learned_controller_status": learned_status,
            "incomplete_methods": incomplete_methods,
            "methods": aggregated,
            "paired_tests": paired_tests,
        }
        (out_root / f"baseline_comparison_{dataset_name}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
