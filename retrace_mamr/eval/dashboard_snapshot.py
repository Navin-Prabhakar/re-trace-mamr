"""Shared read-only snapshot builder for Vercel static dashboard and local frontend."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def _summarize_phase6(path: Path, root: Path) -> dict[str, Any]:
    if not path.exists():
        return {"available": False, "total_events": 0, "unique_trajectories": 0, "action_counts": {}}
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    action_counts = dict(Counter(event.get("action", "UNKNOWN") for event in events))
    trajectory_ids = {event.get("trajectory_id") or event.get("problem_id") for event in events}
    return {
        "available": True,
        "total_events": len(events),
        "unique_trajectories": len(trajectory_ids),
        "action_counts": action_counts,
        "source": str(path.relative_to(root)),
    }


def _summarize_controller(meta_path: Path, val_path: Path, hist_path: Path) -> dict[str, Any]:
    meta = _read_json(meta_path, {})
    val = _read_json(val_path, {})
    history = _read_json(hist_path, [])
    if not meta and not val:
        return {"available": False}
    tm = meta.get("training_metadata", {})
    splits = tm.get("split_counts", {})
    total_examples = sum(int(v) for v in splits.values()) if splits else None
    compact_history = [
        {
            "epoch": row.get("epoch"),
            "train_accuracy": row.get("train_accuracy"),
            "val_accuracy": row.get("val_accuracy"),
            "val_macro_f1": row.get("val_macro_f1"),
            "train_loss": row.get("train_loss"),
            "val_loss": row.get("val_loss"),
        }
        for row in (history if isinstance(history, list) else [])
    ]
    return {
        "available": True,
        "model_config": meta.get("model_config", {}),
        "seed": tm.get("seed"),
        "device": tm.get("device"),
        "epochs_run": tm.get("epochs_run"),
        "best_epoch": tm.get("best_epoch"),
        "selection_metric": tm.get("selection_metric"),
        "class_weighting": tm.get("class_weighting"),
        "split_counts": splits,
        "total_examples": total_examples,
        "class_distributions": tm.get("class_distributions", {}),
        "validation_metrics": val,
        "training_history": compact_history,
        "python_version": tm.get("python_version"),
        "torch_version": tm.get("torch_version"),
        "evaluated_in_saved_gsm8k_phase9": False,
    }


def _summarize_phase3_pilots(phase3_dir: Path) -> list[dict[str, Any]]:
    if not phase3_dir.exists():
        return []
    pilots: list[dict[str, Any]] = []
    for path in sorted(phase3_dir.glob("phase3_eval_*.json")):
        payload = _read_json(path, {})
        metrics = payload.get("metrics", {})
        cfg = payload.get("config", {})
        pilots.append(
            {
                "file": path.name,
                "timestamp": payload.get("timestamp"),
                "backend": metrics.get("backend") or cfg.get("backend") or "unknown",
                "model_name": str(metrics.get("model_name") or cfg.get("model_name") or "").split("/")[-1] or "unknown",
                "total_questions": metrics.get("total_questions"),
                "correct_answers": metrics.get("correct_answers"),
                "accuracy_pct": metrics.get("accuracy"),
                "avg_tokens_per_q": metrics.get("avg_tokens_per_q"),
                "total_inference_time_s": metrics.get("total_inference_time_s"),
            }
        )
    return pilots


def build_dashboard_snapshot(root: Path) -> dict[str, Any]:
    """Assemble all saved ReTrace-MAMR Phase 3/6/8/9 data into one read-only snapshot."""
    baseline_path = root / "results/phase9/tables/main_baseline_comparison.csv"
    ablation_path = root / "results/phase9/tables/ablation_comparison.csv"
    report_path = root / "results/phase9/PHASE9_EVALUATION_REPORT.md"
    baseline_json_path = root / "results/phase9/baseline_comparison_gsm8k.json"
    phase6_path = root / "results/phase6/recovery_events.jsonl"
    ctrl_meta_path = root / "checkpoints/controller/controller_metadata.json"
    ctrl_val_path = root / "checkpoints/controller/validation_metrics.json"
    ctrl_hist_path = root / "checkpoints/controller/training_history.json"
    math_report_path = root / "results/phase9_math500/PHASE9_EVALUATION_REPORT.md"

    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    baseline_json = _read_json(baseline_json_path, {})

    dataset_match = re.search(r"\*\*Dataset:\*\* `([^`]+)` \((\d+) problems\)", report)
    seed_match = re.search(r"\*\*Seeds:\*\* `\[([^]]+)\]`", report)
    model_match = re.search(r"\*\*Base Model:\*\* `([^`]+)`", report)
    seeds = []
    if seed_match:
        seeds = [int(value.strip()) for value in seed_match.group(1).split(",") if value.strip()]

    phase6_summary = _summarize_phase6(phase6_path, root)
    controller_summary = _summarize_controller(ctrl_meta_path, ctrl_val_path, ctrl_hist_path)
    phase3_pilots = _summarize_phase3_pilots(root / "results/phase3")

    tracked = [
        p
        for p in (baseline_path, ablation_path, report_path, phase6_path, ctrl_meta_path, ctrl_val_path)
        if p.exists()
    ]
    last_updated = None
    if tracked:
        latest = max(p.stat().st_mtime for p in tracked)
        last_updated = datetime.fromtimestamp(latest).astimezone().isoformat(timespec="minutes")

    math_eval_done = math_report_path.exists()

    return {
        "project": "ReTrace-MAMR",
        "evaluation_snapshot": {
            "dataset": f"{dataset_match.group(1)} test subset" if dataset_match else "Unknown saved dataset",
            "questions_per_seed": int(dataset_match.group(2)) if dataset_match else None,
            "seeds": seeds,
            "base_model": model_match.group(1).split("/")[-1] if model_match else "Not recorded",
            "compute_hardware": "PARAM Rudra; CUDA availability reported for Phase 9; exact allocated GPU not preserved in report artifact",
            "backbone_updated": False,
            "source": "Phase 3, Phase 6, Phase 8 controller, and Phase 9 report/CSVs in this repository",
            "last_updated_local": last_updated,
        },
        "published_base_paper": {
            "citation": "Zhang et al., ICLR 2026, Table 11 (Appendix H.6), Qwen2.5-3B-Instruct.",
            "note": "Published scores use the paper's MATH-trained RL protocol; local runs use frozen Qwen2.5-3B-Instruct on a 25-question subset.",
            "rows": [
                {"method": "ReMA", "gsm8k": 0.8317, "math500": 0.6260},
                {"method": "Dr. MAMR", "gsm8k": 0.8537, "math500": 0.6620},
            ],
        },
        "dataset_status": {
            "GSM8K": {
                "status": "completed_snapshot",
                "detail": "Saved 25-question x 3-seed Phase 9 baseline & ablation aggregates on Qwen2.5-3B-Instruct (executed prior to the Dec 9 controller retrain).",
            },
            "MATH-500": {
                "status": "completed_snapshot" if math_eval_done else "in_progress_pipeline",
                "detail": (
                    "Saved Phase 9 MATH-500 evaluation results are synchronized."
                    if math_eval_done
                    else "The owner reports that MATH-500 work is in progress. No Phase 9 MATH-500 result files or job-status record are present in this workspace snapshot. Phase 6 events are saved, but their log does not identify the dataset."
                ),
            },
        },
        "phase3_pilots": phase3_pilots,
        "phase6_collection": phase6_summary,
        "controller_training": controller_summary,
        "baselines": _read_csv(baseline_path),
        "ablations": _read_csv(ablation_path),
        "paired_tests": baseline_json.get("paired_tests", {}),
        "limitations": [
            "The saved Phase 9 GSM8K benchmark table is a 25-question subset over three seeds evaluated before the Dec 9 controller retrain.",
            "The owner reports MATH-500 work in progress, but this workspace has no Phase 9 MATH-500 outputs or scheduler-status record. Phase 6 events do not include a dataset label, so they cannot be attributed to MATH-500 from this file alone.",
            "The Dec 9 controller checkpoint reports 382 examples split 273/45/64 and best validation macro-F1 1.00 at epoch 26; validation contains no ROLLBACK_1/2/3 examples, and no saved test-split metrics or dataset split files are available for independent audit.",
            "Phase 6 event logs contain 829 action events across 230 trajectory identifiers; the log labels the controller/policy as heuristic in the trajectory id, not the dataset.",
            "The exact PARAM Rudra GPU allocation, CPU, RAM, CUDA driver, and Phase 9 decoding settings are not recorded in the saved report.",
            "Discarded-token ratio values above 1.0 occur in the saved GSM8K Phase 9 aggregates and should not be interpreted as literal percentages.",
        ],
    }
