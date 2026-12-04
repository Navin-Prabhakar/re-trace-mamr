"""Label Quality and Leakage Validation Module for Phase 7."""

from typing import Dict, Any, List, Tuple
from retrace_mamr.train.label_generation import VALID_LABELS, CONFIDENCE_LEVELS

FORBIDDEN_LEAKAGE_KEYS = {
    "ground_truth",
    "reference_answer",
    "final_answer",
    "is_correct",
    "future_action",
    "future_verification",
    "retrospective_label",
}


class LabelQualityValidator:
    """Validates generated retrospective labels and checks for feature/label leakage."""

    def __init__(self, max_window_k: int = 3):
        self.max_window_k = max_window_k

    def validate_example(self, example: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validates a single controller training example.

        Returns (is_valid, list_of_rejection_reasons).
        Never silently repairs invalid labels.
        """
        reasons: List[str] = []

        label = example.get("retrospective_label")
        conf = example.get("label_confidence")
        reason = example.get("label_reason", "")
        source = example.get("label_source", "")
        state_features = example.get("state_features", {}) or {}
        record_status = example.get("record_status", "VALID")

        if record_status == "INVALID":
            reasons.append("source_trajectory_invalid")

        if conf not in CONFIDENCE_LEVELS:
            reasons.append(f"invalid_label_confidence:{conf}")

        # Ambiguous / unlabeled examples are preserved in audit, not valid supervised targets
        if label in ("AMBIGUOUS", "UNLABELED"):
            reasons.append(f"non_actionable_label:{label}")
            return False, reasons

        if label not in VALID_LABELS:
            reasons.append(f"unsupported_action_label:{label}")

        if not reason or not str(reason).strip():
            reasons.append("missing_label_reason")

        if not source or not str(source).strip():
            reasons.append("missing_label_source")

        # Validate rollback depth & checkpoint eligibility
        if isinstance(label, str) and label.startswith("ROLLBACK_"):
            try:
                depth = int(label.split("_")[1])
            except (IndexError, ValueError):
                reasons.append(f"malformed_rollback_label:{label}")
                depth = -1
            avail_depths = example.get("available_rollback_depths", [])
            elig_ids = example.get("eligible_checkpoint_ids", [])
            if depth < 1 or depth > self.max_window_k:
                reasons.append(f"rollback_depth_out_of_bounds:{depth}")
            elif depth not in avail_depths or not elig_ids:
                reasons.append(f"rollback_target_unavailable_or_ineligible:depth={depth}")

        # Validate FINISH has final answer evidence
        if label == "FINISH":
            has_ans = state_features.get("has_valid_answer", 0.0) > 0.5
            outcome_ref = example.get("final_outcome_reference", {}) or {}
            if not has_ans and not outcome_ref.get("is_correct"):
                reasons.append("finish_label_missing_final_answer_evidence")

        # Leakage check on state_features
        leaked_keys = [k for k in state_features.keys() if k in FORBIDDEN_LEAKAGE_KEYS]
        if leaked_keys:
            reasons.append(f"future_or_ground_truth_leakage_in_features:{','.join(leaked_keys)}")

        return len(reasons) == 0, reasons
