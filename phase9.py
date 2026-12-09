"""Phase 9 CLI: Main Evaluation, Baseline Comparison, Ablations, and Report Generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from retrace_mamr.eval.main_evaluation import check_phase_readiness, run_main_evaluation


def _load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Phase 9: Main Evaluation")
    parser.add_argument(
        "--mode",
        choices=["smoke_test", "eval", "readiness"],
        default="smoke_test",
    )
    parser.add_argument("--config", default="configs/main_evaluation.yaml")
    parser.add_argument("--ablation_config", default="configs/ablations.yaml")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--num_questions", type=int, default=None)
    parser.add_argument("--backend", choices=["mock", "huggingface"], default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--skip_ablations", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if raw result JSONs already exist")
    args = parser.parse_args(argv)

    eval_cfg = _load_yaml(args.config)
    abl_cfg = _load_yaml(args.ablation_config)

    if args.mode == "readiness":
        rep = check_phase_readiness(
            eval_cfg.get("learned_controller_checkpoint", "checkpoints/controller")
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.mode == "smoke_test":
        eval_cfg.setdefault("model", {})["backend"] = "mock"
        eval_cfg["model"]["device"] = "cpu"
        eval_cfg.setdefault("dataset", {})["name"] = "sample"
        eval_cfg["dataset"]["num_questions"] = 3
        eval_cfg["dataset"]["seeds"] = [42, 123]
        eval_cfg["output_dir"] = args.output_dir or "results/phase9_smoke"
        eval_cfg["methods"] = [
            "rema",
            "continue_only",
            "always_revise",
            "always_rollback_1",
            "full_restart",
            "heuristic",
            "learned_controller",
        ]
        if Path("checkpoints/controller_smoke/model.pt").exists() and not Path("checkpoints/controller/model.pt").exists():
            eval_cfg["learned_controller_checkpoint"] = "checkpoints/controller_smoke"
        if abl_cfg.get("ablations"):
            abl_cfg["ablations"] = abl_cfg["ablations"][:4]
    else:
        if args.dataset:
            eval_cfg.setdefault("dataset", {})["name"] = args.dataset
        if args.num_questions is not None:
            eval_cfg.setdefault("dataset", {})["num_questions"] = args.num_questions
        if args.backend:
            eval_cfg.setdefault("model", {})["backend"] = args.backend
        if args.device:
            eval_cfg.setdefault("model", {})["device"] = args.device
        if args.model_name:
            eval_cfg.setdefault("model", {})["name"] = args.model_name
        if args.output_dir:
            eval_cfg["output_dir"] = args.output_dir

    out = run_main_evaluation(
        eval_config=eval_cfg,
        ablation_config=abl_cfg,
        run_ablations=not args.skip_ablations,
        local_files_only=args.local_files_only,
        cache_dir=args.cache_dir,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "readiness": out["readiness"],
        "report_path": out["artifacts"]["report_path"],
        "tables": out["artifacts"]["csv_tables"],
        "plots_count": len(out["artifacts"]["plots"]),
        "incomplete_methods": out["baseline_summary"].get("incomplete_methods", {}),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
