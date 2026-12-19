"""Phase 9: Controlled ablation runner (verification, causal, disagreement, K, token cost, controller)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline
from retrace_mamr.eval.baseline_comparison import seed_everything
from retrace_mamr.eval.efficiency_metrics import compute_efficiency_metrics
from retrace_mamr.eval.recovery_metrics import compute_phase9_recovery_metrics
from retrace_mamr.eval.statistical_analysis import aggregate_seed_metrics


class Phase9AblationRunner:
    """Runs Phase 9 ablations changing only one controlled variable at a time."""

    def __init__(
        self,
        model_name: str,
        backend: str = "mock",
        device: str = "cpu",
        local_files_only: bool = False,
        cache_dir: Optional[str] = None,
        max_turns: int = 4,
        token_budget: int = 4096,
        shared_client: Optional[LLMClient] = None,
    ):
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.local_files_only = local_files_only
        self.cache_dir = cache_dir
        self.max_turns = max_turns
        self.token_budget = token_budget
        self._shared_client: Optional[LLMClient] = shared_client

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

    def run_ablations(
        self,
        dataset_name: str,
        records: List[Dict[str, Any]],
        ablation_configs: List[Dict[str, Any]],
        seeds: List[int],
        output_dir: str | Path,
        learned_controller_dir: Optional[str | Path] = None,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        learned_controller = None
        if learned_controller_dir:
            ckpt = Path(learned_controller_dir)
            if (ckpt / "model.pt").exists() and (ckpt / "controller_metadata.json").exists():
                from retrace_mamr.recovery.learned_controller import LearnedRecoveryController
                learned_controller = LearnedRecoveryController.load_checkpoint(ckpt, device="cpu")

        summary_by_ablation: Dict[str, Any] = {}
        incomplete_ablations: Dict[str, str] = {}

        for cfg in ablation_configs:
            name = str(cfg["name"])
            k_val = int(cfg.get("k", 3))
            use_verifier = bool(cfg.get("use_verifier", True))
            ctrl_type = str(cfg.get("controller_type", "heuristic"))

            if ctrl_type == "learned_controller" and learned_controller is None:
                incomplete_ablations[name] = "NOT EVALUATED: learned controller checkpoint missing."
                continue

            pipeline: Optional[TwoAgentPipeline] = None

            rec_cfg = {
                "max_actions_per_problem": 5,
                "max_restarts": 2,
                "use_token_cost": bool(cfg.get("use_token_cost", True)),
                "hide_verifier_features": bool(cfg.get("hide_verifier_features", False)),
                "thresholds": {
                    "disagreement_warning": 0.50 if cfg.get("use_disagreement", True) else 999.0,
                    "disagreement_high": 0.80 if cfg.get("use_disagreement", True) else 999.0,
                    "causal_drop_warning": -0.20 if cfg.get("use_causal", True) else -999.0,
                },
                "rollback": {
                    "default_window": k_val,
                    "allow_unverified_checkpoints": not use_verifier,
                },
            }

            seed_runs: List[Dict[str, Any]] = []
            for seed in seeds:
                raw_path = out_root / f"{dataset_name}_{name}_seed{seed}.json"
                if raw_path.exists() and not overwrite:
                    results = json.loads(raw_path.read_text(encoding="utf-8"))["results"]
                else:
                    if pipeline is None:
                        pipeline = TwoAgentPipeline(
                            client=self._get_client(),
                            enable_memory=True,
                            enable_verification=True,
                            memory_k=k_val,
                        )
                    seed_everything(seed)
                    results = []
                    for idx, rec in enumerate(records, start=1):
                        qid = rec.get("id", idx)
                        res = pipeline.solve_problem_with_recovery(
                            question=rec.get("question") or rec.get("problem", ""),
                            question_id=qid,
                            reference_answer=rec.get("reference_answer") or rec.get("answer", ""),
                            final_answer=rec.get("final_answer", ""),
                            max_turns=self.max_turns,
                            token_budget=self.token_budget,
                            baseline_mode=ctrl_type,
                            recovery_config=rec_cfg,
                            log_dir=str(out_root / f"logs_{name}_s{seed}"),
                            learned_controller=learned_controller if ctrl_type == "learned_controller" else None,
                            disable_verification_ablation=not use_verifier,
                        )
                        results.append(res)
                    raw_path.write_text(
                        json.dumps({"ablation": name, "config": cfg, "seed": seed, "results": results}, indent=2),
                        encoding="utf-8",
                    )

                seed_runs.append({
                    "seed": seed,
                    "recovery": compute_phase9_recovery_metrics(results),
                    "efficiency": compute_efficiency_metrics(results),
                })

            summary_by_ablation[name] = {
                "config": cfg,
                "pass_at_1": aggregate_seed_metrics([s["recovery"]["pass_at_1"] for s in seed_runs]),
                "recovery_success_rate": aggregate_seed_metrics(
                    [s["recovery"]["recovery_success_rate"] for s in seed_runs]
                ),
                "avg_discarded_token_ratio": aggregate_seed_metrics(
                    [s["efficiency"]["avg_discarded_token_ratio"] for s in seed_runs]
                ),
                "invalid_rollback_rate": aggregate_seed_metrics(
                    [s["recovery"]["invalid_rollback_rate"] for s in seed_runs]
                ),
                "avg_tokens_per_problem": aggregate_seed_metrics(
                    [s["efficiency"]["avg_tokens_per_problem"] for s in seed_runs]
                ),
            }

        out_payload = {
            "dataset": dataset_name,
            "num_problems": len(records),
            "seeds": list(seeds),
            "ablations": summary_by_ablation,
            "incomplete_ablations": incomplete_ablations,
        }
        (out_root / f"ablation_summary_{dataset_name}.json").write_text(
            json.dumps(out_payload, indent=2), encoding="utf-8"
        )
        return out_payload
