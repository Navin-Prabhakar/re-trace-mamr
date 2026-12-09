"""Phase 7 CLI: Controller Data Collection and Retrospective Labeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from retrace_mamr.train.data_statistics import DatasetStatisticsReporter
from retrace_mamr.train.dataset_split import ProblemGroupedSplitter
from retrace_mamr.train.trajectory_dataset import (
    ControllerDatasetBuilder,
    Phase6LogIngestor,
)


def load_controller_data_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {
            "input_log_dir": "results/phase6",
            "output_dir": "data/controller_dataset",
            "max_window_k": 3,
            "max_turns": 6,
            "export_parquet": True,
            "splits": {
                "train_ratio": 0.70,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "seed": 42,
            },
        }
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_collection(
    input_log_dir: str | Path,
    output_dir: str | Path,
    max_window_k: int = 3,
    max_turns: int = 6,
    export_parquet: bool = True,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    ingestor = Phase6LogIngestor()
    trajectories, ingestion_report = ingestor.ingest_directory(input_log_dir)

    builder = ControllerDatasetBuilder(
        max_window_k=max_window_k,
        max_turns=max_turns,
    )
    artifacts = builder.build_dataset(
        trajectories=trajectories,
        output_dir=output_dir,
        export_parquet=export_parquet,
    )

    splitter = ProblemGroupedSplitter()
    split_result = splitter.split(
        examples=artifacts.valid_examples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        output_dir=Path(output_dir) / "splits",
    )

    reporter = DatasetStatisticsReporter()
    report = reporter.build_report(
        ingestion_report=ingestion_report,
        artifacts=artifacts,
        split_result=split_result,
    )
    report_path = reporter.save_report(
        report, Path(output_dir) / "dataset_statistics.json"
    )
    report["statistics_report_path"] = report_path
    print(reporter.format_summary(report))
    return report


def _create_synthetic_demo_logs(demo_log_dir: Path) -> None:
    """Create clearly marked synthetic Phase 6 fixture logs for CPU demo."""
    demo_log_dir.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "timestamp": "2026-12-03T00:00:00Z",
        "baseline_mode": "heuristic",
        "k": 3,
        "metrics": {"pass_at_1": 0.6667},
        "results": [
            {
                "id": "demo_1",
                "dataset_source": "synthetic_demo_fixture",
                "baseline_mode": "heuristic",
                "is_correct": True,
                "turns_executed": 2,
                "total_tokens": 310,
                "discarded_tokens": 0,
                "recovery_action_count": 2,
                "restart_count": 0,
                "recovery_events": [
                    {
                        "problem_id": "demo_1",
                        "trajectory_id": "synthetic_demo::p1",
                        "turn_id": 1,
                        "action": "CONTINUE",
                        "rollback_depth": None,
                        "checkpoint_id": "demo_1_t1",
                        "checkpoint_verification_status": "PASSED",
                        "checkpoint_eligibility": True,
                        "features": {
                            "disagreement_score": 0.1,
                            "causal_influence": 0.85,
                            "checkpoint_confidence": 0.95,
                        },
                        "decision_reason": "low disagreement and verified checkpoint",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "180",
                        "tokens_before_action": 150,
                    },
                    {
                        "problem_id": "demo_1",
                        "trajectory_id": "synthetic_demo::p1",
                        "turn_id": 2,
                        "action": "FINISH",
                        "rollback_depth": None,
                        "checkpoint_id": "demo_1_t2",
                        "checkpoint_verification_status": "PASSED",
                        "checkpoint_eligibility": True,
                        "features": {
                            "disagreement_score": 0.0,
                            "causal_influence": 0.90,
                            "checkpoint_confidence": 0.98,
                        },
                        "decision_reason": "verified final answer converged",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "180",
                        "tokens_before_action": 310,
                    },
                ],
            },
            {
                "id": "demo_2",
                "dataset_source": "synthetic_demo_fixture",
                "baseline_mode": "heuristic",
                "is_correct": False,
                "turns_executed": 2,
                "total_tokens": 420,
                "discarded_tokens": 180,
                "recovery_action_count": 2,
                "restart_count": 0,
                "recovery_events": [
                    {
                        "problem_id": "demo_2",
                        "trajectory_id": "synthetic_demo::p2",
                        "turn_id": 1,
                        "action": "CONTINUE",
                        "rollback_depth": None,
                        "checkpoint_id": "demo_2_t1",
                        "checkpoint_verification_status": "PASSED",
                        "checkpoint_eligibility": True,
                        "features": {
                            "disagreement_score": 0.2,
                            "causal_influence": 0.70,
                            "checkpoint_confidence": 0.90,
                        },
                        "decision_reason": "initial verified step",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "10",
                        "tokens_before_action": 180,
                    },
                    {
                        "problem_id": "demo_2",
                        "trajectory_id": "synthetic_demo::p2",
                        "turn_id": 2,
                        "action": "ROLLBACK_1",
                        "rollback_depth": 1,
                        "checkpoint_id": "demo_2_t1",
                        "checkpoint_verification_status": "FAILED",
                        "checkpoint_eligibility": False,
                        "features": {
                            "disagreement_score": 0.9,
                            "causal_influence": 0.30,
                            "checkpoint_confidence": 0.25,
                        },
                        "decision_reason": "math verification failed at turn 2",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "12",
                        "discarded_token_count": 180,
                        "tokens_before_action": 420,
                    },
                ],
            },
        ],
    }
    (demo_log_dir / "phase6_synthetic_demo.json").write_text(
        json.dumps(eval_payload, indent=2), encoding="utf-8"
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ReTrace-MAMR Phase 7: Controller Data Collection"
    )
    parser.add_argument(
        "--mode",
        choices=["collect", "demo"],
        default="collect",
        help="collect: ingest real Phase 6 logs; demo: run on clearly labeled synthetic fixture.",
    )
    parser.add_argument(
        "--config",
        default="configs/controller_data.yaml",
        help="Path to controller_data.yaml",
    )
    parser.add_argument("--input_dir", default=None, help="Override Phase 6 log dir")
    parser.add_argument("--output_dir", default=None, help="Override output dataset dir")
    args = parser.parse_args(argv)

    cfg = load_controller_data_config(args.config)
    split_cfg = cfg.get("splits", {})

    if args.mode == "demo":
        demo_in = Path("results/phase7_demo_input")
        demo_out = Path(args.output_dir or "data/controller_dataset_demo")
        _create_synthetic_demo_logs(demo_in)
        print("[DEMO MODE] Using clearly marked synthetic Phase 6 fixture logs.")
        run_collection(
            input_log_dir=demo_in,
            output_dir=demo_out,
            max_window_k=int(cfg.get("max_window_k", 3)),
            max_turns=int(cfg.get("max_turns", 6)),
            export_parquet=bool(cfg.get("export_parquet", True)),
            train_ratio=float(split_cfg.get("train_ratio", 0.70)),
            val_ratio=float(split_cfg.get("val_ratio", 0.15)),
            test_ratio=float(split_cfg.get("test_ratio", 0.15)),
            seed=int(split_cfg.get("seed", 42)),
        )
        return 0

    run_collection(
        input_log_dir=args.input_dir or cfg.get("input_log_dir", "results/phase6"),
        output_dir=args.output_dir or cfg.get("output_dir", "data/controller_dataset"),
        max_window_k=int(cfg.get("max_window_k", 3)),
        max_turns=int(cfg.get("max_turns", 6)),
        export_parquet=bool(cfg.get("export_parquet", True)),
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
        seed=int(split_cfg.get("seed", 42)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
