"""Build the read-only Vercel dashboard payload from saved Phase 9 artifacts."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "vercel-site" / "results.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_phase6(path: Path) -> dict:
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
        "source": str(path.relative_to(ROOT)),
    }


def summarize_controller(meta_path: Path, val_path: Path) -> dict:
    meta = read_json(meta_path)
    val = read_json(val_path)
    if not meta and not val:
        return {"available": False}
    tm = meta.get("training_metadata", {})
    splits = tm.get("split_counts", {})
    total_examples = sum(int(v) for v in splits.values()) if splits else None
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
        "python_version": tm.get("python_version"),
        "torch_version": tm.get("torch_version"),
        "evaluated_in_saved_gsm8k_phase9": False,
    }


def main() -> None:
    baseline_path = ROOT / "results/phase9/tables/main_baseline_comparison.csv"
    ablation_path = ROOT / "results/phase9/tables/ablation_comparison.csv"
    report_path = ROOT / "results/phase9/PHASE9_EVALUATION_REPORT.md"
    phase6_path = ROOT / "results/phase6/recovery_events.jsonl"
    ctrl_meta_path = ROOT / "checkpoints/controller/controller_metadata.json"
    ctrl_val_path = ROOT / "checkpoints/controller/validation_metrics.json"
    math_report_path = ROOT / "results/phase9_math500/PHASE9_EVALUATION_REPORT.md"

    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

    dataset_match = re.search(r"\*\*Dataset:\*\* `([^`]+)` \((\d+) problems\)", report)
    seed_match = re.search(r"\*\*Seeds:\*\* `\[([^]]+)\]`", report)
    model_match = re.search(r"\*\*Base Model:\*\* `([^`]+)`", report)
    seeds = []
    if seed_match:
        seeds = [int(value.strip()) for value in seed_match.group(1).split(",") if value.strip()]

    phase6_summary = summarize_phase6(phase6_path)
    controller_summary = summarize_controller(ctrl_meta_path, ctrl_val_path)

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

    payload = {
        "project": "ReTrace-MAMR",
        "evaluation_snapshot": {
            "dataset": f"{dataset_match.group(1)} test subset" if dataset_match else "Unknown saved dataset",
            "questions_per_seed": int(dataset_match.group(2)) if dataset_match else None,
            "seeds": seeds,
            "base_model": model_match.group(1).split("/")[-1] if model_match else "Not recorded",
            "compute_hardware": "PARAM Rudra; CUDA availability reported for Phase 9; exact allocated GPU not recorded",
            "backbone_updated": False,
            "source": "Phase 6 events, Phase 8 controller checkpoint, and Phase 9 report/CSVs in this repository",
            "last_updated_local": last_updated,
        },
        "published_base_paper": {
            "citation": "Zhang et al., ICLR 2026, Table 11 (Appendix H.6), Qwen2.5-3B-Instruct.",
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
        "phase6_collection": phase6_summary,
        "controller_training": controller_summary,
        "baselines": read_csv(baseline_path),
        "ablations": read_csv(ablation_path),
        "limitations": [
            "The saved Phase 9 GSM8K benchmark table is a 25-question subset over three seeds evaluated before the Dec 9 controller retrain.",
            "The owner reports MATH-500 work in progress, but this workspace has no Phase 9 MATH-500 outputs or scheduler-status record. Phase 6 events do not include a dataset label, so they cannot be attributed to MATH-500 from this file alone.",
            "The Dec 9 controller checkpoint reports 382 examples split 273/45/64 and best validation macro-F1 1.00 at epoch 26; validation contains no ROLLBACK_1/2/3 examples, and no saved test-split metrics or dataset split files are available for independent audit.",
            "Phase 6 event logs contain 829 action events across 230 trajectory identifiers; the log labels the controller/policy as heuristic in the trajectory id, not the dataset.",
            "The exact PARAM Rudra GPU allocation, CPU, RAM, CUDA driver, and Phase 9 decoding settings are not recorded in the saved report.",
            "In the Dec 9 controller validation split (45 examples), ROLLBACK_1/2/3 have zero validation support despite reaching 1.00 macro-F1 on the four present classes.",
            "Discarded-token ratio values above 1.0 occur in the saved GSM8K Phase 9 aggregates and should not be interpreted as literal percentages.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)} with {len(payload['baselines'])} baseline rows and {len(payload['ablations'])} ablation rows")


if __name__ == "__main__":
    main()
