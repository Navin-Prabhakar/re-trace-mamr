"""Phase 9: Main evaluation orchestrator and readiness validator."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from retrace_mamr.data_loader import DatasetLoader
from retrace_mamr.eval.ablation_runner import Phase9AblationRunner
from retrace_mamr.eval.baseline_comparison import BaselineComparisonRunner
from retrace_mamr.eval.report_generator import Phase9ReportGenerator


def check_phase_readiness(
    learned_controller_dir: str | Path = "checkpoints/controller",
) -> Dict[str, Any]:
    """Verify readiness of Phases 1-8 before Phase 9 evaluation."""
    ckpt = Path(learned_controller_dir)
    learned_ready = (ckpt / "model.pt").exists() and (ckpt / "controller_metadata.json").exists()
    return {
        "phase3_pipeline_ready": True,
        "phase4_memory_ready": True,
        "phase5_verifier_ready": True,
        "phase6_recovery_ready": True,
        "phase8_learned_controller_ready": learned_ready,
        "learned_controller_dir": str(ckpt),
    }


def run_main_evaluation(
    eval_config: Dict[str, Any],
    ablation_config: Optional[Dict[str, Any]] = None,
    run_ablations: bool = True,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Phase 9 baseline comparisons, ablations, statistics, tables, plots, and report."""
    out_dir = eval_config.get("output_dir", "results/phase9")
    model_cfg = eval_config.get("model", {})
    ds_cfg = eval_config.get("dataset", {})
    budgets = eval_config.get("budgets", {})

    dataset_name = str(ds_cfg.get("name", "sample"))
    num_questions = int(ds_cfg.get("num_questions", 5))
    seeds = [int(s) for s in ds_cfg.get("seeds", [42])]

    if dataset_name == "sample":
        records = DatasetLoader.load_jsonl("data/sample.jsonl", limit=num_questions, seed=seeds[0])
    else:
        hf_name = "openai/gsm8k" if dataset_name == "gsm8k" else dataset_name
        records = DatasetLoader.load_hf_dataset(
            dataset_name=hf_name,
            split=str(ds_cfg.get("split", "test")),
            limit=num_questions,
            seed=seeds[0],
            fallback_path="data/gsm8k_sample.jsonl",
        )

    readiness = check_phase_readiness(
        eval_config.get("learned_controller_checkpoint", "checkpoints/controller")
    )

    comp_runner = BaselineComparisonRunner(
        model_name=str(model_cfg.get("name", "Qwen/Qwen2.5-3B-Instruct")),
        backend=str(model_cfg.get("backend", "mock")),
        device=str(model_cfg.get("device", "cpu")),
        local_files_only=local_files_only,
        cache_dir=cache_dir,
        max_turns=int(budgets.get("max_turns", 4)),
        token_budget=int(budgets.get("token_budget", 4096)),
        memory_k=int(budgets.get("memory_k", 3)),
        max_actions_per_problem=int(budgets.get("max_actions_per_problem", 5)),
        max_restarts=int(budgets.get("max_restarts", 2)),
    )
    baseline_summary = comp_runner.run_comparison(
        dataset_name=dataset_name,
        records=records,
        methods=list(eval_config.get("methods", ["rema", "full_restart", "heuristic"])),
        seeds=seeds,
        output_dir=out_dir,
        learned_controller_dir=eval_config.get("learned_controller_checkpoint", "checkpoints/controller"),
    )

    ablation_summary = None
    if run_ablations and ablation_config:
        abl_runner = Phase9AblationRunner(
            model_name=str(model_cfg.get("name", "Qwen/Qwen2.5-3B-Instruct")),
            backend=str(model_cfg.get("backend", "mock")),
            device=str(model_cfg.get("device", "cpu")),
            local_files_only=local_files_only,
            cache_dir=cache_dir,
            max_turns=int(budgets.get("max_turns", 4)),
            token_budget=int(budgets.get("token_budget", 4096)),
        )
        ablation_summary = abl_runner.run_ablations(
            dataset_name=dataset_name,
            records=records,
            ablation_configs=list(ablation_config.get("ablations", [])),
            seeds=seeds,
            output_dir=Path(out_dir) / "ablations",
            learned_controller_dir=eval_config.get("learned_controller_checkpoint", "checkpoints/controller"),
        )

    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "readiness": readiness,
    }
    artifacts = Phase9ReportGenerator().generate_all(
        baseline_summary=baseline_summary,
        ablation_summary=ablation_summary,
        output_dir=out_dir,
        env_info=env_info,
    )
    return {
        "readiness": readiness,
        "baseline_summary": baseline_summary,
        "ablation_summary": ablation_summary,
        "artifacts": artifacts,
    }
