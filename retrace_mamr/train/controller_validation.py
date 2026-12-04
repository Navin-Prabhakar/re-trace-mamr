"""Phase 8: Dataset validation, leakage checks, and split integrity verification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List

from retrace_mamr.train.label_generation import VALID_LABELS
from retrace_mamr.train.label_validation import FORBIDDEN_LEAKAGE_KEYS
from retrace_mamr.train.trajectory_dataset import FEATURE_SCHEMA


@dataclass
class ControllerValidationReport:
    """Summary of Phase 7 split validation before Phase 8 training."""

    is_valid_for_training: bool = False
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    split_counts: Dict[str, int] = field(default_factory=dict)
    class_distributions: Dict[str, Dict[str, int]] = field(default_factory=dict)
    missing_rates: Dict[str, float] = field(default_factory=dict)
    duplicate_examples_removed: int = 0
    zero_problem_overlap: bool = True
    zero_trajectory_overlap: bool = True
    leakage_keys_detected: List[str] = field(default_factory=list)


class ControllerDatasetValidator:
    """Validates Phase 7 splits for supervised Phase 8 controller training."""

    def validate_splits(
        self,
        splits: Dict[str, List[Dict[str, Any]]],
        require_non_empty_val: bool = True,
    ) -> ControllerValidationReport:
        report = ControllerValidationReport()
        train_rows = splits.get("train", [])
        val_rows = splits.get("validation", [])
        test_rows = splits.get("test", [])

        report.split_counts = {
            "train": len(train_rows),
            "validation": len(val_rows),
            "test": len(test_rows),
        }

        if len(train_rows) == 0:
            report.errors.append("Training split is empty (0 examples).")
        if require_non_empty_val and len(val_rows) == 0:
            report.errors.append(
                "Validation split is empty (0 examples). Collect Phase 6 trajectories "
                "across more unique problems before full Phase 8 training."
            )
        if len(test_rows) == 0:
            report.warnings.append("Test split has 0 examples.")

        # Problem-level & trajectory-level overlap check across splits.
        pids = {
            name: {str(r.get("problem_id", "")) for r in rows if r.get("problem_id")}
            for name, rows in splits.items()
        }
        tids = {
            name: {str(r.get("trajectory_id", "")) for r in rows if r.get("trajectory_id")}
            for name, rows in splits.items()
        }
        if (
            (pids["train"] & pids["validation"])
            or (pids["train"] & pids["test"])
            or (pids["validation"] & pids["test"])
        ):
            report.zero_problem_overlap = False
            report.errors.append("Data leakage: problem_id overlaps across splits.")

        if (
            (tids["train"] & tids["validation"])
            or (tids["train"] & tids["test"])
            or (tids["validation"] & tids["test"])
        ):
            report.zero_trajectory_overlap = False
            report.errors.append("Data leakage: trajectory_id overlaps across splits.")

        expected_keys = set(FEATURE_SCHEMA.keys())
        leaked_found: set[str] = set()
        seen_ids: set[str] = set()

        for split_name, rows in splits.items():
            dist: Counter[str] = Counter()
            for idx, row in enumerate(rows):
                ex_id = str(row.get("example_id") or f"{split_name}_{idx}")
                if ex_id in seen_ids:
                    report.duplicate_examples_removed += 1
                seen_ids.add(ex_id)

                label = row.get("retrospective_label")
                if label in ("AMBIGUOUS", "UNLABELED") or label not in VALID_LABELS:
                    report.errors.append(
                        f"Invalid supervised label {label!r} in {split_name} ({ex_id})."
                    )
                else:
                    dist[str(label)] += 1

                feats = row.get("state_features") or row.get("features") or {}
                for bad_key in FORBIDDEN_LEAKAGE_KEYS:
                    if bad_key in feats:
                        leaked_found.add(bad_key)

                missing_schema = expected_keys - set(feats.keys())
                if missing_schema:
                    report.warnings.append(
                        f"{split_name}:{ex_id} missing schema keys {sorted(missing_schema)}"
                    )
            report.class_distributions[split_name] = dict(sorted(dist.items()))

        if leaked_found:
            report.leakage_keys_detected = sorted(leaked_found)
            report.errors.append(
                f"Feature leakage detected: {report.leakage_keys_detected}"
            )

        if train_rows:
            for feat in FEATURE_SCHEMA:
                miss = sum(
                    1
                    for r in train_rows
                    if (r.get("state_features") or r.get("features") or {}).get(feat)
                    is None
                )
                report.missing_rates[feat] = round(miss / len(train_rows), 4)

        report.is_valid_for_training = len(report.errors) == 0
        return report
