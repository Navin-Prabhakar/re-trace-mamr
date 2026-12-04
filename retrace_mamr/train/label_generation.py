"""Retrospective Recovery-Label Generation for Phase 7.

Derives retrospective candidate action labels from Phase 6 trajectories and
subsequent outcome evidence while preserving observed actions separately and
marking uncertain/counterfactual cases as AMBIGUOUS or UNLABELED.
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional

VALID_LABELS = (
    "CONTINUE",
    "REVISE_LAST",
    "ROLLBACK_1",
    "ROLLBACK_2",
    "ROLLBACK_3",
    "FULL_RESTART",
    "FINISH",
)

CONFIDENCE_LEVELS = (
    "HIGH_CONFIDENCE",
    "MEDIUM_CONFIDENCE",
    "LOW_CONFIDENCE",
    "AMBIGUOUS",
    "UNLABELED",
)


@dataclass
class RetrospectiveLabelResult:
    retrospective_label: str
    label_confidence: str
    label_reason: str
    label_source: str
    is_usable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RetrospectiveLabelGenerator:
    """Assigns evidence-backed retrospective labels without overwriting observed actions."""

    def __init__(self, max_window_k: int = 3):
        self.max_window_k = max_window_k

    def generate_label(
        self,
        step_record: Dict[str, Any],
        trajectory_steps: List[Dict[str, Any]],
        is_final_correct: Optional[bool],
        eligible_depths: List[int],
    ) -> RetrospectiveLabelResult:
        """Generates a retrospective label for a single decision step."""
        turn_id = int(step_record.get("turn_id", 1))
        observed_action = str(step_record.get("action", ""))
        exec_status = str(step_record.get("execution_status", ""))
        v_status = str(step_record.get("checkpoint_verification_status", "NOT_CHECKED"))
        features = step_record.get("features", {}) or {}
        has_valid_ans = features.get("has_valid_answer", 0.0) > 0.5
        has_finish_tag = features.get("has_finish_tag", 0.0) > 0.5
        is_last_step = turn_id == max((int(s.get("turn_id", 0)) for s in trajectory_steps), default=turn_id)

        if is_final_correct is None:
            return RetrospectiveLabelResult(
                retrospective_label="UNLABELED",
                label_confidence="UNLABELED",
                label_reason="missing_final_outcome_evidence",
                label_source="outcome_check",
                is_usable=False,
            )

        # Case 1: Correct final outcome on last step with valid answer -> FINISH
        if is_last_step and is_final_correct and has_valid_ans:
            return RetrospectiveLabelResult(
                retrospective_label="FINISH",
                label_confidence="HIGH_CONFIDENCE",
                label_reason="final_step_produced_evaluator_verified_correct_answer",
                label_source="phase2_evaluator_and_final_step",
                is_usable=True,
            )

        # Case 2: Observed ROLLBACK_k succeeded and led to correct final answer -> ROLLBACK_k
        if observed_action.startswith("ROLLBACK_") and exec_status == "succeeded":
            try:
                depth = int(observed_action.split("_")[1])
            except (IndexError, ValueError):
                depth = 0
            if 1 <= depth <= self.max_window_k and depth in eligible_depths:
                if is_final_correct:
                    return RetrospectiveLabelResult(
                        retrospective_label=observed_action,
                        label_confidence="HIGH_CONFIDENCE",
                        label_reason="executed_rollback_to_eligible_checkpoint_preceded_correct_solution",
                        label_source="phase6_execution_and_final_outcome",
                        is_usable=True,
                    )
                return RetrospectiveLabelResult(
                    retrospective_label="AMBIGUOUS",
                    label_confidence="AMBIGUOUS",
                    label_reason="rollback_executed_but_final_answer_remained_incorrect",
                    label_source="phase6_execution_and_final_outcome",
                    is_usable=False,
                )

        # Case 3: Observed REVISE_LAST succeeded and trajectory reached correct answer -> REVISE_LAST
        if observed_action == "REVISE_LAST" and exec_status == "succeeded":
            if is_final_correct:
                return RetrospectiveLabelResult(
                    retrospective_label="REVISE_LAST",
                    label_confidence="MEDIUM_CONFIDENCE",
                    label_reason="localized_revision_followed_by_correct_final_answer",
                    label_source="phase6_execution_and_final_outcome",
                    is_usable=True,
                )
            return RetrospectiveLabelResult(
                retrospective_label="AMBIGUOUS",
                label_confidence="AMBIGUOUS",
                label_reason="revision_did_not_produce_correct_final_answer",
                label_source="phase6_execution_and_final_outcome",
                is_usable=False,
            )

        # Case 4: Observed FULL_RESTART succeeded and trajectory reached correct answer -> FULL_RESTART
        if observed_action == "FULL_RESTART" and exec_status == "succeeded":
            if is_final_correct and not eligible_depths:
                return RetrospectiveLabelResult(
                    retrospective_label="FULL_RESTART",
                    label_confidence="HIGH_CONFIDENCE",
                    label_reason="full_restart_without_eligible_checkpoints_preceded_correct_answer",
                    label_source="phase6_execution_and_final_outcome",
                    is_usable=True,
                )
            return RetrospectiveLabelResult(
                retrospective_label="AMBIGUOUS",
                label_confidence="AMBIGUOUS",
                label_reason="full_restart_counterfactual_uncertain",
                label_source="phase6_execution_and_final_outcome",
                is_usable=False,
            )

        # Case 5: Healthy step that continued to a correct final answer -> CONTINUE
        if v_status == "PASSED" and is_final_correct and not is_last_step:
            return RetrospectiveLabelResult(
                retrospective_label="CONTINUE",
                label_confidence="HIGH_CONFIDENCE" if observed_action == "CONTINUE" else "MEDIUM_CONFIDENCE",
                label_reason="verified_step_in_successful_trajectory",
                label_source="phase5_verification_and_final_outcome",
                is_usable=True,
            )

        # Case 6: Final answer was incorrect and no verified recovery succeeded -> AMBIGUOUS (do not fabricate counterfactual!)
        if not is_final_correct:
            if v_status == "FAILED" and eligible_depths:
                # An eligible checkpoint existed when this step failed, suggesting rollback candidate (low confidence counterfactual)
                nearest_d = min(d for d in eligible_depths if 1 <= d <= self.max_window_k)
                return RetrospectiveLabelResult(
                    retrospective_label=f"ROLLBACK_{nearest_d}",
                    label_confidence="LOW_CONFIDENCE",
                    label_reason="verification_failed_while_eligible_checkpoint_available_counterfactual",
                    label_source="phase5_verification_counterfactual",
                    is_usable=True,
                )
            return RetrospectiveLabelResult(
                retrospective_label="AMBIGUOUS",
                label_confidence="AMBIGUOUS",
                label_reason="incorrect_outcome_without_clear_counterfactual_evidence",
                label_source="outcome_check",
                is_usable=False,
            )

        # Default fallback: consistent finish/continue check
        if has_finish_tag and has_valid_ans and is_final_correct:
            return RetrospectiveLabelResult(
                retrospective_label="FINISH",
                label_confidence="MEDIUM_CONFIDENCE",
                label_reason="finish_tag_with_valid_correct_answer",
                label_source="phase2_evaluator",
                is_usable=True,
            )

        return RetrospectiveLabelResult(
            retrospective_label="AMBIGUOUS",
            label_confidence="AMBIGUOUS",
            label_reason="insufficient_evidence_to_assign_action",
            label_source="conservative_policy",
            is_usable=False,
        )
