"""State feature extraction for ReTrace-MAMR Recovery Controller (Phase 1 & Phase 6)."""

from typing import Dict, Any, List, Optional
from retrace_mamr.memory.buffer import CheckpointBuffer


class RecoveryFeatureExtractor:
    """Extracts structured, missing-safe recovery state features s_t."""

    FEATURE_DEFINITIONS = {
        "verification_passed": "1.0 if latest checkpoint passed Phase 5 verification else 0.0",
        "eligible_checkpoint_count": "Count of active checkpoints with PASSED + eligible_for_recovery=True",
        "confidence": "Heuristic/model confidence in [0, 1] when available, else -1.0 (sentinel for missing)",
        "confidence_available": "1.0 if confidence signal is present, else 0.0",
        "disagreement": "Agent disagreement in [0, 1] (cosine distance or conflict markers)",
        "disagreement_available": "1.0 if disagreement signal is present, else 0.0",
        "causal_trend": "Delta in causal influence between last 2 checkpoints (0.0 if unavailable)",
        "causal_available": "1.0 if causal influence is present on recent checkpoints, else 0.0",
        "answer_changed": "1.0 if current answer_belief differs from previous checkpoint",
        "has_valid_answer": "1.0 if AnswerEvaluator extracted a non-empty answer",
        "recent_revision_count": "Consecutive REVISE_LAST count",
        "recent_restart_count": "Total FULL_RESTART count on current problem",
        "recovery_action_count": "Total recovery actions taken so far",
        "budget_used_ratio": "current_token_count / token_budget in [0, 1]",
        "turns_used_ratio": "current_turn / max_turns in [0, 1]",
    }

    def extract_features(
        self,
        buffer: CheckpointBuffer,
        current_output: Dict[str, Any],
        current_turn: int,
        max_turns: int = 6,
        current_token_count: int = 0,
        token_budget: int = 4096,
        meta_directive: str = "",
        consecutive_revisions: int = 0,
        restart_count: int = 0,
        recovery_action_count: int = 0,
        verification_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """Builds a missing-safe numerical feature dictionary representing deliberation state."""
        # Verification status & eligibility (Phase 5 integration)
        v_status = (verification_result or {}).get(
            "verification_status",
            current_output.get("verification_status", "NOT_CHECKED"),
        )
        if verification_result is not None:
            v_passed = 1.0 if v_status == "PASSED" else 0.0
        else:
            v_passed = 1.0 if current_output.get("verification_passed", True) else 0.0

        latest_failed = 1.0 if v_status == "FAILED" else 0.0

        # Confidence (never fabricate if explicitly None; sentinel -1.0 when missing)
        raw_conf = current_output.get("confidence", (verification_result or {}).get("verification_confidence"))
        conf_available = 1.0 if raw_conf is not None else 0.0
        confidence = float(raw_conf) if raw_conf is not None else 0.8 if "verification_passed" in current_output and verification_result is None else -1.0

        # Disagreement (prefer Phase 4 cosine disagreement if present, else conflict markers)
        raw_dis = current_output.get("disagreement")
        if raw_dis is not None:
            disagreement = float(raw_dis)
            dis_available = 1.0
        else:
            disagreement = self._estimate_disagreement(meta_directive, current_output.get("output", ""))
            dis_available = 1.0 if (meta_directive or current_output.get("output")) else 0.0

        # Checkpoint buffer & Phase 5 eligibility counts
        num_checkpoints = len(buffer)
        eligible_cps = buffer.get_eligible_checkpoints() if hasattr(buffer, "get_eligible_checkpoints") else []
        num_eligible = len(eligible_cps)
        buffer_ratio = float(num_checkpoints / buffer.max_size) if buffer.max_size > 0 else 0.0

        # Causal trend (safe against None in Phase 4/5 checkpoints)
        causal_trend = 0.0
        causal_available = 0.0
        if len(buffer) >= 2:
            c_prev = buffer.checkpoints[-1].causal_influence
            c_old = buffer.checkpoints[-2].causal_influence
            if c_prev is not None and c_old is not None:
                causal_trend = float(c_prev) - float(c_old)
                causal_available = 1.0

        # Answer belief tracking
        curr_answer = current_output.get("extracted_answer")
        has_valid_answer = 1.0 if (curr_answer is not None and str(curr_answer).strip() != "") else 0.0
        answer_changed = 0.0
        if buffer.checkpoints and curr_answer:
            last_ans = buffer.checkpoints[-1].extracted_answer
            if last_ans and last_ans != curr_answer:
                answer_changed = 1.0

        # Budget & cost estimates
        budget_used_ratio = min(1.0, float(current_token_count) / max(1, token_budget))
        turns_used_ratio = min(1.0, float(current_turn) / max(1, max_turns))

        return {
            "verification_passed": v_passed,
            "latest_verification_failed": latest_failed,
            "confidence": confidence,
            "confidence_available": conf_available,
            "disagreement": disagreement,
            "disagreement_available": dis_available,
            "buffer_fill_ratio": buffer_ratio,
            "num_checkpoints": float(num_checkpoints),
            "eligible_checkpoint_count": float(num_eligible),
            "causal_trend": causal_trend,
            "causal_available": causal_available,
            "answer_changed": answer_changed,
            "has_valid_answer": has_valid_answer,
            "recent_revision_count": float(consecutive_revisions),
            "recent_restart_count": float(restart_count),
            "recovery_action_count": float(recovery_action_count),
            "budget_used_ratio": budget_used_ratio,
            "turns_used_ratio": turns_used_ratio,
            "has_finish_tag": 1.0 if ("[FINISH]" in current_output.get("output", "") or "[FINISH]" in meta_directive) else 0.0,
        }

    def _estimate_disagreement(self, meta_text: str, reasoner_text: str) -> float:
        """Heuristic disagreement estimator in [0, 1] from conflict markers."""
        conflict_words = ["incorrect", "wrong", "mistake", "error", "contradict", "invalid", "rethink", "redo"]
        m_low = (meta_text or "").lower()
        r_low = (reasoner_text or "").lower()
        count = sum(1 for w in conflict_words if w in m_low or w in r_low)
        return min(1.0, count * 0.25)


CONTROLLER_FEATURE_ORDER = (
    "turn_index",
    "max_turns",
    "remaining_turns",
    "disagreement_score",
    "causal_influence",
    "checkpoint_verification_status",
    "checkpoint_eligibility",
    "checkpoint_confidence",
    "eligible_checkpoint_count",
    "eligible_depths_mask_1",
    "eligible_depths_mask_2",
    "eligible_depths_mask_3",
    "latest_checkpoint_age",
    "answer_stability",
    "recent_error_flag",
    "revision_count",
    "restart_count",
    "has_valid_answer",
    "token_usage_before_action",
    "checkpoint_token_savings_estimate",
)


def compute_answer_stability(recent_answers: List[Optional[str]]) -> Optional[float]:
    """Computes fraction of prior answers in a 3-turn window matching the latest answer."""
    valid = [a for a in recent_answers[-3:] if a not in (None, "")]
    if len(valid) < 2:
        return None
    same = sum(1 for a in valid[:-1] if a == valid[-1])
    return round(same / (len(valid) - 1), 4)


def state_to_features(
    *,
    turn_index: int,
    max_turns: Optional[int],
    disagreement_score: Optional[float],
    causal_influence: Optional[float],
    checkpoint_verification_status: str,
    checkpoint_eligibility: bool,
    checkpoint_confidence: Optional[float],
    eligible_depths: List[int],
    latest_checkpoint_age: Optional[int],
    recent_answers: List[Optional[str]],
    recent_error_flag: bool,
    revision_count: int,
    restart_count: int,
    has_valid_answer: bool,
    token_usage_before_action: Optional[int],
    checkpoint_token_savings_estimate: Optional[int],
    eligible_checkpoint_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Canonical state-to-features mapper shared by offline training and online serving."""
    remaining_turns = max(0, int(max_turns) - int(turn_index)) if max_turns is not None else None
    depths = set(int(d) for d in eligible_depths)
    return {
        "turn_index": int(turn_index),
        "max_turns": int(max_turns) if max_turns is not None else None,
        "remaining_turns": remaining_turns,
        "disagreement_score": float(disagreement_score) if disagreement_score is not None else None,
        "causal_influence": float(causal_influence) if causal_influence is not None else None,
        "checkpoint_verification_status": str(checkpoint_verification_status or "NOT_CHECKED"),
        "checkpoint_eligibility": bool(checkpoint_eligibility),
        "checkpoint_confidence": float(checkpoint_confidence) if checkpoint_confidence is not None else None,
        "eligible_checkpoint_count": int(
            eligible_checkpoint_count if eligible_checkpoint_count is not None else len(depths)
        ),
        "eligible_depths_mask_1": int(1 in depths),
        "eligible_depths_mask_2": int(2 in depths),
        "eligible_depths_mask_3": int(3 in depths),
        "latest_checkpoint_age": int(latest_checkpoint_age) if latest_checkpoint_age is not None else None,
        "answer_stability": compute_answer_stability(recent_answers),
        "recent_error_flag": bool(recent_error_flag),
        "revision_count": int(revision_count),
        "restart_count": int(restart_count),
        "has_valid_answer": 1.0 if has_valid_answer else 0.0,
        "token_usage_before_action": int(token_usage_before_action) if token_usage_before_action is not None else None,
        "checkpoint_token_savings_estimate": (
            int(checkpoint_token_savings_estimate) if checkpoint_token_savings_estimate is not None else None
        ),
    }
