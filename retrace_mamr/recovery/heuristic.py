"""Rule-Based / Heuristic Recovery Controller for ReTrace-MAMR (Phase 1 & Phase 6)."""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from retrace_mamr.memory.buffer import CheckpointBuffer
from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.recovery.features import RecoveryFeatureExtractor


VALID_BASE_ACTIONS = ("CONTINUE", "REVISE_LAST", "ROLLBACK_1", "ROLLBACK_2", "ROLLBACK_3", "FULL_RESTART", "FINISH")
BASELINE_MODES = (
    "heuristic",
    "continue_only",
    "always_revise",
    "always_rollback_1",
    "full_restart",
    "dr_mamr_restart",
    "confidence_threshold",
    "m0_direct",
    "m1_stop",
    "m3_revise",
    "m4_matched_reset",
    "m4b_tuned_restart",
    "budget_aware_retrace",
)


@dataclass
class RecoveryDecision:
    """Structured Phase 6 controller decision record."""

    action: str
    rollback_depth: Optional[int] = None
    reason: str = ""
    features: Dict[str, float] = field(default_factory=dict)
    checkpoint_id: Optional[str] = None
    is_valid: bool = True
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    baseline_mode: str = "heuristic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HeuristicRecoveryController:
    """Interpretable rule-based recovery controller using Phase 5 eligibility & features."""

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        disagreement_threshold: float = 0.50,
        disagreement_high: float = 0.80,
        causal_drop_threshold: float = -0.20,
        max_actions_per_problem: int = 5,
        max_consecutive_revisions: int = 2,
        max_restarts: int = 2,
        default_window: int = 3,
        allow_unverified_checkpoints: bool = False,
        require_evaluator_check: bool = True,
        baseline_mode: str = "heuristic",
        feature_extractor: Optional[RecoveryFeatureExtractor] = None,
        use_token_cost: bool = True,
        eta_token_cost: float = 0.05,
    ):
        self.confidence_threshold = confidence_threshold
        self.disagreement_threshold = disagreement_threshold
        self.disagreement_high = disagreement_high
        self.causal_drop_threshold = causal_drop_threshold
        self.max_actions_per_problem = max_actions_per_problem
        self.max_consecutive_revisions = max_consecutive_revisions
        self.max_restarts = max_restarts
        self.default_window = default_window
        self.allow_unverified_checkpoints = allow_unverified_checkpoints
        self.require_evaluator_check = require_evaluator_check
        self.baseline_mode = baseline_mode if baseline_mode in BASELINE_MODES else "heuristic"
        self.feature_extractor = feature_extractor or RecoveryFeatureExtractor()
        self.use_token_cost = bool(use_token_cost)
        self.eta_token_cost = float(eta_token_cost) if self.use_token_cost else 0.0

    def extract_features(self, state: Dict[str, Any]) -> Dict[str, float]:
        """Extracts state features from a pipeline state dict."""
        return self.feature_extractor.extract_features(
            buffer=state["buffer"],
            current_output=state.get("current_output", {}),
            current_turn=int(state.get("current_turn", 1)),
            max_turns=int(state.get("max_turns", 6)),
            current_token_count=int(state.get("current_token_count", 0)),
            token_budget=int(state.get("token_budget", 4096)),
            meta_directive=state.get("meta_directive", ""),
            consecutive_revisions=int(state.get("consecutive_revisions", 0)),
            restart_count=int(state.get("restart_count", 0)),
            recovery_action_count=int(state.get("recovery_action_count", 0)),
            verification_result=state.get("verification_result"),
        )

    def _find_nearest_eligible_checkpoint(
        self,
        buffer: CheckpointBuffer,
        require_passed: bool = True,
    ) -> Optional[tuple]:
        """Finds nearest eligible checkpoint and its 1-based rollback depth in active buffer."""
        if not buffer or not buffer.checkpoints:
            return None
        for idx, cp in enumerate(reversed(buffer.checkpoints)):
            depth = idx + 1
            if depth > self.default_window:
                break
            if require_passed and not self.allow_unverified_checkpoints:
                if cp.verification_status == "PASSED" and getattr(cp, "eligible_for_recovery", False):
                    return cp, depth
            else:
                if cp.verification_passed:
                    return cp, depth
        return None

    def choose_action(self, state: Dict[str, Any]) -> RecoveryDecision:
        """Selects a structured RecoveryDecision according to the configured policy/baseline."""
        buffer: CheckpointBuffer = state["buffer"]
        raw_output: Dict[str, Any] = state.get("current_output", {})
        current_turn = int(state.get("current_turn", 1))
        consecutive_revisions = int(state.get("consecutive_revisions", 0))
        restart_count = int(state.get("restart_count", 0))
        recovery_actions = int(state.get("recovery_action_count", 0))
        features = self.extract_features(state)

        # Global budget / turn safety termination
        if features.get("turns_used_ratio", 0.0) >= 1.0 or features.get("budget_used_ratio", 0.0) >= 0.95:
            return RecoveryDecision(
                action="FINISH",
                reason="turn_or_token_budget_reached",
                features=features,
                baseline_mode=self.baseline_mode,
            )

        # Baseline modes for controlled comparison (Section 12)
        if self.baseline_mode == "continue_only":
            if features.get("has_finish_tag", 0.0) > 0.5 and features.get("has_valid_answer", 0.0) > 0.5:
                return RecoveryDecision(action="FINISH", reason="continue_only_finish", features=features, baseline_mode=self.baseline_mode)
            return RecoveryDecision(action="CONTINUE", reason="continue_only_baseline", features=features, baseline_mode=self.baseline_mode)

        if self.baseline_mode == "always_revise":
            if consecutive_revisions < self.max_consecutive_revisions:
                return RecoveryDecision(action="REVISE_LAST", reason="always_revise_baseline", features=features, baseline_mode=self.baseline_mode)
            return RecoveryDecision(action="FINISH", reason="max_revisions_reached", features=features, baseline_mode=self.baseline_mode)

        if self.baseline_mode == "always_rollback_1":
            elig = self._find_nearest_eligible_checkpoint(buffer)
            if elig and recovery_actions < self.max_actions_per_problem:
                cp, depth = elig
                return RecoveryDecision(
                    action=f"ROLLBACK_{min(3, depth)}",
                    rollback_depth=min(3, depth),
                    checkpoint_id=cp.checkpoint_id,
                    reason="always_rollback_1_baseline",
                    features=features,
                    baseline_mode=self.baseline_mode,
                )
            return RecoveryDecision(action="CONTINUE", reason="no_eligible_checkpoint_for_rollback_1", features=features, baseline_mode=self.baseline_mode)

        if self.baseline_mode == "m0_direct":
            return RecoveryDecision(action="FINISH", reason="m0_direct_single_pass", features=features, baseline_mode=self.baseline_mode)

        if self.baseline_mode == "m1_stop":
            if features.get("has_valid_answer", 0.0) > 0.5:
                return RecoveryDecision(action="FINISH", reason="m1_stop_first_valid_candidate", features=features, baseline_mode=self.baseline_mode)
            return RecoveryDecision(action="CONTINUE", reason="m1_stop_continue_no_answer", features=features, baseline_mode=self.baseline_mode)

        if self.baseline_mode == "m4b_tuned_restart":
            v_failed = features.get("latest_verification_failed", 0.0) > 0.5
            high_dis = features.get("disagreement_available", 0.0) > 0.5 and features.get("disagreement", 0.0) >= self.disagreement_threshold
            low_conf = features.get("confidence_available", 0.0) > 0.5 and features.get("confidence", 1.0) < self.confidence_threshold
            if (v_failed or high_dis or low_conf or raw_output.get("is_restart", False)) and restart_count < self.max_restarts:
                return RecoveryDecision(action="FULL_RESTART", reason="m4b_tuned_restart_gate", features=features, baseline_mode=self.baseline_mode)
            if features.get("has_valid_answer", 0.0) > 0.5:
                return RecoveryDecision(action="FINISH", reason="m4b_tuned_restart_finish", features=features, baseline_mode=self.baseline_mode)
            return RecoveryDecision(action="CONTINUE", reason="m4b_tuned_restart_continue", features=features, baseline_mode=self.baseline_mode)

        if self.baseline_mode in ("full_restart", "dr_mamr_restart"):
            if self.baseline_mode == "full_restart" and restart_count < self.max_restarts:
                return RecoveryDecision(action="FULL_RESTART", reason="full_restart_baseline", features=features, baseline_mode=self.baseline_mode)
            if raw_output.get("is_restart", False) and restart_count < self.max_restarts:
                return RecoveryDecision(action="FULL_RESTART", reason="dr_mamr_explicit_restart", features=features, baseline_mode=self.baseline_mode)
            if features.get("has_valid_answer", 0.0) > 0.5:
                return RecoveryDecision(action="FINISH", reason="dr_mamr_answer_ready", features=features, baseline_mode=self.baseline_mode)
            return RecoveryDecision(action="CONTINUE", reason="dr_mamr_continue", features=features, baseline_mode=self.baseline_mode)

        # Full Phase 6 Heuristic Policy Hierarchy (Steps 1 - 5)
        # Step 1: Can the task finish? (requires valid answer + [FINISH] signal from Meta-Thinker)
        has_valid_ans = features.get("has_valid_answer", 0.0) > 0.5
        v_passed = features.get("verification_passed", 0.0) > 0.5
        if has_valid_ans and features.get("has_finish_tag", 0.0) > 0.5 and v_passed:
            return RecoveryDecision(
                action="FINISH",
                reason="valid_answer_and_verified_finish",
                features=features,
                baseline_mode=self.baseline_mode,
            )

        # Enforce max recovery actions per problem
        if recovery_actions >= self.max_actions_per_problem:
            if has_valid_ans:
                return RecoveryDecision(action="FINISH", reason="max_recovery_actions_reached_with_answer", features=features, baseline_mode=self.baseline_mode)
            return RecoveryDecision(action="CONTINUE", reason="max_recovery_actions_reached_continue", features=features, baseline_mode=self.baseline_mode)

        # Step 2 & 4: Explicit <restart>, verification failure, or high disagreement -> ROLLBACK(k) or FULL_RESTART
        v_failed = features.get("latest_verification_failed", 0.0) > 0.5 or not v_passed
        high_disagreement = (
            features.get("disagreement_available", 0.0) > 0.5
            and features.get("disagreement", 0.0) >= self.disagreement_high
        )
        causal_drop = (
            features.get("causal_available", 0.0) > 0.5
            and features.get("causal_trend", 0.0) <= self.causal_drop_threshold
        )

        if raw_output.get("is_restart", False) or v_failed or high_disagreement or causal_drop:
            elig = self._find_nearest_eligible_checkpoint(buffer)
            if elig is not None:
                cp, depth = elig
                depth_bounded = min(3, max(1, depth))
                return self._apply_matched_control_override(
                    RecoveryDecision(
                        action=f"ROLLBACK_{depth_bounded}",
                        rollback_depth=depth_bounded,
                        checkpoint_id=cp.checkpoint_id,
                        reason="contamination_or_failure_with_eligible_checkpoint",
                        features=features,
                        baseline_mode=self.baseline_mode,
                    ),
                    consecutive_revisions,
                    restart_count,
                )
            # No eligible checkpoint: try REVISE_LAST if localized & within limit, else FULL_RESTART
            if consecutive_revisions < self.max_consecutive_revisions and current_turn <= 1 and not raw_output.get("is_restart", False):
                return self._apply_budget_gate(
                    RecoveryDecision(
                        action="REVISE_LAST",
                        reason="localized_latest_turn_issue_revision",
                        features=features,
                        baseline_mode=self.baseline_mode,
                    ),
                    state,
                    has_valid_ans,
                )
            if restart_count < self.max_restarts:
                return self._apply_budget_gate(
                    self._apply_matched_control_override(
                        RecoveryDecision(
                            action="FULL_RESTART",
                            reason="contaminated_without_eligible_checkpoint",
                            features=features,
                            baseline_mode=self.baseline_mode,
                        ),
                        consecutive_revisions,
                        restart_count,
                    ),
                    state,
                    has_valid_ans,
                )

        # Step 3: Localized warning (moderate disagreement or low confidence) -> REVISE_LAST
        moderate_disagreement = (
            features.get("disagreement_available", 0.0) > 0.5
            and features.get("disagreement", 0.0) >= self.disagreement_threshold
        )
        low_conf = (
            features.get("confidence_available", 0.0) > 0.5
            and features.get("confidence", 1.0) < self.confidence_threshold
        )
        if (moderate_disagreement or low_conf) and consecutive_revisions < self.max_consecutive_revisions:
            return self._apply_budget_gate(
                RecoveryDecision(
                    action="REVISE_LAST",
                    reason="moderate_warning_localized_revision",
                    features=features,
                    baseline_mode=self.baseline_mode,
                ),
                state,
                has_valid_ans,
            )

        # Step 5: Healthy trajectory -> CONTINUE
        decision = RecoveryDecision(
            action="CONTINUE",
            reason="healthy_trajectory_continue",
            features=features,
            baseline_mode=self.baseline_mode,
        )
        return self._apply_matched_control_override(decision, consecutive_revisions, restart_count)

    def _apply_matched_control_override(
        self,
        decision: RecoveryDecision,
        consecutive_revisions: int,
        restart_count: int,
    ) -> RecoveryDecision:
        """Applies M3/M4 matched-trigger overrides while preserving shared trigger & stop rules."""
        if self.baseline_mode == "m4_matched_reset" and decision.action.startswith("ROLLBACK_"):
            if restart_count < self.max_restarts:
                return RecoveryDecision(
                    action="FULL_RESTART",
                    reason=f"m4_matched_reset_from_{decision.action}",
                    features=decision.features,
                    baseline_mode=self.baseline_mode,
                )
            return RecoveryDecision(
                action="CONTINUE",
                reason="m4_matched_reset_max_restarts_reached",
                features=decision.features,
                baseline_mode=self.baseline_mode,
            )
        if self.baseline_mode == "m3_revise" and (
            decision.action.startswith("ROLLBACK_") or decision.action == "FULL_RESTART"
        ):
            if consecutive_revisions < self.max_consecutive_revisions:
                return RecoveryDecision(
                    action="REVISE_LAST",
                    reason=f"m3_revise_from_{decision.action}",
                    features=decision.features,
                    baseline_mode=self.baseline_mode,
                )
            return RecoveryDecision(
                action="CONTINUE",
                reason="m3_revise_max_revisions_reached",
                features=decision.features,
                baseline_mode=self.baseline_mode,
            )
        return decision

    def _apply_budget_gate(
        self,
        decision: RecoveryDecision,
        state: Dict[str, Any],
        has_valid_answer: bool,
        headroom_multiplier: float = 2.0,
    ) -> RecoveryDecision:
        """Suppresses FULL_RESTART/REVISE_LAST when remaining budget < 2x mean turn cost."""
        if self.baseline_mode != "budget_aware_retrace":
            return decision
        if decision.action not in ("FULL_RESTART", "REVISE_LAST"):
            return decision
        current_tokens = max(0, int(state.get("current_token_count", 0)))
        token_budget = max(1, int(state.get("token_budget", 4096)))
        current_turn = max(1, int(state.get("current_turn", 1)))
        remaining = max(0, token_budget - current_tokens)
        mean_turn_tokens = current_tokens / current_turn
        if remaining >= headroom_multiplier * mean_turn_tokens:
            return decision
        fallback_action = "FINISH" if has_valid_answer else "CONTINUE"
        return RecoveryDecision(
            action=fallback_action,
            reason=f"budget_gate_suppressed_{decision.action}_rem={remaining}_need={int(headroom_multiplier * mean_turn_tokens)}",
            features=decision.features,
            baseline_mode=self.baseline_mode,
        )

    def explain_decision(self, state: Dict[str, Any], decision: RecoveryDecision) -> str:
        """Returns a human-readable explanation of the recovery decision."""
        return (
            f"Action={decision.action} | Mode={decision.baseline_mode} | "
            f"Reason={decision.reason} | Checkpoint={decision.checkpoint_id or 'None'} | "
            f"Valid={decision.is_valid}"
        )

    # Backward-compatible Phase 1 signature
    def select_action(
        self,
        features: Dict[str, float],
        buffer: CheckpointBuffer,
        raw_output: Dict[str, Any],
        current_turn: int,
    ) -> str:
        """Selects recovery action string (Phase 1 backward-compatible API)."""
        if features.get("has_finish_tag", 0.0) > 0.5 or features.get("turns_used_ratio", 0.0) >= 1.0:
            return "FINISH"
        if features.get("budget_used_ratio", 0.0) >= 0.95:
            return "FINISH"

        if raw_output.get("is_restart", False):
            if len(buffer) >= 1:
                rollback_info = buffer.select_rollback_target(current_turn)
                if rollback_info:
                    steps_back = min(3, max(1, rollback_info[1]))
                    return f"ROLLBACK_{steps_back}"
            return "FULL_RESTART"

        if features.get("verification_passed", 1.0) < 0.5:
            if len(buffer) == 0 or current_turn <= 1:
                return "REVISE_LAST"
            rollback_info = buffer.select_rollback_target(current_turn)
            if rollback_info:
                steps_back = min(3, max(1, rollback_info[1]))
                return f"ROLLBACK_{steps_back}"
            return "REVISE_LAST"

        if (
            features.get("disagreement", 0.0) >= self.disagreement_threshold
            or features.get("causal_trend", 0.0) <= self.causal_drop_threshold
        ):
            if len(buffer) >= 2:
                return "ROLLBACK_1"
            elif len(buffer) == 1:
                return "REVISE_LAST"

        if features.get("confidence", 1.0) < self.confidence_threshold and features.get("confidence", 1.0) >= 0.0:
            return "REVISE_LAST"

        return "CONTINUE"
