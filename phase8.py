"""Phase 8 CLI: Train, validate, or smoke-test the learned recovery controller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from retrace_mamr.recovery.learned_controller import LearnedRecoveryController
from retrace_mamr.train.controller_dataset import Phase7SplitDatasetLoader
from retrace_mamr.train.controller_validation import ControllerDatasetValidator
from retrace_mamr.train.train_controller import (
    Phase8ControllerTrainer,
    compute_classification_metrics,
)


def load_training_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {
            "dataset": {"splits_dir": "data/controller_dataset/splits"},
            "checkpoint_dir": "checkpoints/controller",
            "model": {
                "architecture": "mlp",
                "hidden_dims": [32, 16],
                "activation": "relu",
                "dropout": 0.20,
            },
            "preprocessing": {"add_missing_indicators": True, "standardize": True},
            "training": {
                "seed": 42,
                "learning_rate": 0.001,
                "weight_decay": 0.01,
                "batch_size": 16,
                "max_epochs": 50,
                "early_stopping_patience": 10,
                "selection_metric": "val_macro_f1",
                "class_weighting": "balanced",
                "grad_clip_norm": 1.0,
                "device": "cpu",
            },
        }
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _build_synthetic_smoke_splits() -> Dict[str, List[Dict[str, Any]]]:
    """Create a clearly marked synthetic multi-problem Phase 7 split for CPU smoke test."""
    def _row(pid: str, turn: int, label: str, v_status: str, dis: float, elig_1: int) -> Dict[str, Any]:
        return {
            "example_id": f"smoke_{pid}::t{turn}",
            "problem_id": pid,
            "trajectory_id": f"smoke_traj_{pid}",
            "retrospective_label": label,
            "label_confidence": "HIGH_CONFIDENCE",
            "state_features": {
                "turn_index": turn,
                "max_turns": 6,
                "remaining_turns": 6 - turn,
                "disagreement_score": dis,
                "causal_influence": 0.8 if v_status == "PASSED" else 0.2,
                "checkpoint_verification_status": v_status,
                "checkpoint_eligibility": v_status == "PASSED",
                "checkpoint_confidence": 0.9 if v_status == "PASSED" else 0.3,
                "eligible_checkpoint_count": elig_1,
                "eligible_depths_mask_1": elig_1,
                "eligible_depths_mask_2": 0,
                "eligible_depths_mask_3": 0,
                "latest_checkpoint_age": 0,
                "answer_stability": 1.0 if label in ("CONTINUE", "FINISH") else 0.0,
                "recent_error_flag": v_status == "FAILED",
                "revision_count": 0,
                "restart_count": 0,
                "has_valid_answer": 1.0,
                "token_usage_before_action": 150 * turn,
                "checkpoint_token_savings_estimate": 0,
            },
        }

    return {
        "train": [
            _row("p1", 1, "CONTINUE", "PASSED", 0.1, 1),
            _row("p1", 2, "FINISH", "PASSED", 0.0, 1),
            _row("p2", 1, "CONTINUE", "PASSED", 0.15, 1),
            _row("p2", 2, "ROLLBACK_1", "FAILED", 0.85, 1),
            _row("p3", 1, "REVISE_LAST", "PENDING", 0.6, 0),
            _row("p3", 2, "FULL_RESTART", "FAILED", 0.95, 0),
            _row("p4", 1, "CONTINUE", "PASSED", 0.1, 1),
            _row("p4", 2, "FINISH", "PASSED", 0.05, 1),
            _row("p5", 2, "ROLLBACK_1", "FAILED", 0.9, 1),
            _row("p6", 1, "REVISE_LAST", "PENDING", 0.55, 0),
        ],
        "validation": [
            _row("p7", 1, "CONTINUE", "PASSED", 0.1, 1),
            _row("p7", 2, "FINISH", "PASSED", 0.0, 1),
            _row("p8", 2, "ROLLBACK_1", "FAILED", 0.88, 1),
            _row("p9", 1, "REVISE_LAST", "PENDING", 0.65, 0),
        ],
        "test": [
            _row("p10", 1, "CONTINUE", "PASSED", 0.1, 1),
        ],
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ReTrace-MAMR Phase 8: Controller Training"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "validate_val", "smoke_test"],
        default="train",
    )
    parser.add_argument("--config", default="configs/controller_training.yaml")
    parser.add_argument("--splits_dir", default=None)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args(argv)

    cfg = load_training_config(args.config)
    if args.device is not None:
        cfg.setdefault("training", {})["device"] = args.device
    splits_dir = args.splits_dir or cfg.get("dataset", {}).get(
        "splits_dir", "data/controller_dataset/splits"
    )
    ckpt_dir = args.checkpoint_dir or cfg.get("checkpoint_dir", "checkpoints/controller")

    if args.mode == "smoke_test":
        print("[SMOKE TEST] Running Phase 8 training on clearly marked synthetic splits.")
        splits = _build_synthetic_smoke_splits()
        trainer = Phase8ControllerTrainer(cfg)
        result = trainer.train(
            splits=splits,
            dataset_fingerprint="synthetic_smoke_v1",
            checkpoint_dir="checkpoints/controller_smoke",
        )
        print(json.dumps(result, indent=2))
        return 0 if result.get("status") == "success" else 1

    loader = Phase7SplitDatasetLoader()
    splits, fingerprint = loader.load_splits(splits_dir)

    if args.mode == "validate_val":
        validator = ControllerDatasetValidator()
        vrep = validator.validate_splits(splits, require_non_empty_val=True)
        if not vrep.is_valid_for_training:
            print(json.dumps({"status": "dataset_invalid", "errors": vrep.errors}, indent=2))
            return 1
        device = str(cfg.get("training", {}).get("device", "cpu"))
        controller = LearnedRecoveryController.load_checkpoint(ckpt_dir, device=device)
        y_true = [controller.action_to_idx[r["retrospective_label"]] for r in splits["validation"]]
        y_pred = [
            controller.action_to_idx[controller.predict(r["state_features"])["action"]]
            for r in splits["validation"]
        ]
        metrics = compute_classification_metrics(y_true, y_pred, controller.action_names)
        print(json.dumps(metrics, indent=2))
        return 0

    trainer = Phase8ControllerTrainer(cfg)
    result = trainer.train(
        splits=splits,
        dataset_fingerprint=fingerprint,
        checkpoint_dir=ckpt_dir,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
