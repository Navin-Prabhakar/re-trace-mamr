"""Lightweight Learned Recovery Controller Policy for ReTrace-MAMR."""

from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone
import os
import math
import json
import logging

from retrace_mamr.memory.buffer import CheckpointBuffer
from retrace_mamr.memory.replay import SelectiveReplayEngine, ReplayResult
from retrace_mamr.recovery.heuristic import HeuristicRecoveryController, RecoveryDecision

logger = logging.getLogger("ReTrace-RecoveryPolicy")


ACTIONS = ["CONTINUE", "REVISE_LAST", "ROLLBACK_1", "ROLLBACK_2", "ROLLBACK_3", "FULL_RESTART", "FINISH"]


class LearnedRecoveryPolicy:
    """Lightweight parametric policy (pi_rec) for recovery action selection."""

    def __init__(self, feature_dim: int = 10, hidden_dim: int = 32, num_actions: int = len(ACTIONS)):
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.action_names = ACTIONS

        # Weights: W1 (feature_dim x hidden_dim), b1, W2 (hidden_dim x num_actions), b2
        self.W1 = [[0.01 * ((i + j) % 5 - 2) for j in range(hidden_dim)] for i in range(feature_dim)]
        self.b1 = [0.0] * hidden_dim
        self.W2 = [[0.01 * ((i * j) % 7 - 3) for j in range(num_actions)] for i in range(hidden_dim)]
        self.b2 = [0.0] * num_actions

        # Prior bias toward CONTINUE
        self.b2[0] = 1.0

    def forward_with_cache(self, feature_vector: List[float]):
        """Forward pass caching intermediate pre- and post-activations for backprop."""
        hidden = []
        for j in range(self.hidden_dim):
            val = self.b1[j] + sum(feature_vector[i] * self.W1[i][j] for i in range(self.feature_dim))
            hidden.append(max(0.0, val))  # ReLU

        logits = []
        for k in range(self.num_actions):
            val = self.b2[k] + sum(hidden[j] * self.W2[j][k] for j in range(self.hidden_dim))
            logits.append(val)

        max_logit = max(logits)
        exp_logits = [math.exp(x - max_logit) for x in logits]
        sum_exp = sum(exp_logits)
        probs = [x / sum_exp for x in exp_logits]
        return hidden, probs

    def backward_step(
        self,
        feature_vector: List[float],
        target_idx: int,
        lr: float = 0.01,
        l2_reg: float = 1e-4,
    ) -> float:
        """Executes full 2-layer backpropagation gradient descent."""
        hidden, probs = self.forward_with_cache(feature_vector)
        loss = -math.log(max(1e-12, probs[target_idx]))

        # Output gradient: dL/dLogits = probs - one_hot(target)
        grad_out = [probs[k] - (1.0 if k == target_idx else 0.0) for k in range(self.num_actions)]

        # Backprop through W2: dL/dHidden = sum_k (grad_out[k] * W2[j][k])
        grad_hidden = [0.0] * self.hidden_dim
        for j in range(self.hidden_dim):
            if hidden[j] > 0.0:  # ReLU derivative
                grad_hidden[j] = sum(grad_out[k] * self.W2[j][k] for k in range(self.num_actions))

        # Weight updates for W2, b2
        for j in range(self.hidden_dim):
            for k in range(self.num_actions):
                grad_w2 = hidden[j] * grad_out[k] + (l2_reg * self.W2[j][k])
                self.W2[j][k] -= lr * grad_w2

        for k in range(self.num_actions):
            self.b2[k] -= lr * grad_out[k]

        # Weight updates for W1, b1
        for i in range(self.feature_dim):
            for j in range(self.hidden_dim):
                grad_w1 = feature_vector[i] * grad_hidden[j] + (l2_reg * self.W1[i][j])
                self.W1[i][j] -= lr * grad_w1

        for j in range(self.hidden_dim):
            self.b1[j] -= lr * grad_hidden[j]

        return loss

    def forward(self, feature_vector: List[float]) -> List[float]:
        """Forward pass with ReLU and Softmax in pure Python/NumPy."""
        _, probs = self.forward_with_cache(feature_vector)
        return probs

    def predict_action(self, feature_dict: Dict[str, float]) -> str:
        """Predicts the argmax action given state feature dictionary."""
        # Order must match feature extraction
        keys = [
            "verification_passed", "confidence", "disagreement", "buffer_fill_ratio",
            "num_checkpoints", "causal_trend", "answer_changed", "budget_used_ratio",
            "turns_used_ratio", "has_finish_tag"
        ]
        vec = [feature_dict.get(k, 0.0) for k in keys]
        probs = self.forward(vec)
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return self.action_names[best_idx]

    def save_weights(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                "feature_dim": self.feature_dim, "hidden_dim": self.hidden_dim,
                "action_names": self.action_names
            }, f, indent=2)

    def load_weights(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.W1 = data["W1"]
            self.b1 = data["b1"]
            self.W2 = data["W2"]
            self.b2 = data["b2"]
            self.feature_dim = data["feature_dim"]
            self.hidden_dim = data["hidden_dim"]
            self.action_names = data["action_names"]


class RecoveryPolicyExecutor:
    """Cleanly separates feature extraction, decision, action validation, and execution."""

    def __init__(
        self,
        controller: Optional[HeuristicRecoveryController] = None,
        replay_engine: Optional[SelectiveReplayEngine] = None,
        max_window_k: int = 3,
        log_dir: str = "results/phase6",
    ):
        self.controller = controller or HeuristicRecoveryController(default_window=max_window_k)
        self.replay_engine = replay_engine or SelectiveReplayEngine()
        self.max_window_k = max_window_k
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.events: List[Dict[str, Any]] = []

    def validate_action(
        self,
        decision: RecoveryDecision,
        state: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Validates an action and rollback depth before execution."""
        action = decision.action
        if action not in ACTIONS:
            return False, f"unsupported_action:{action}"

        buffer: CheckpointBuffer = state["buffer"]
        if action.startswith("ROLLBACK_"):
            try:
                depth = int(action.split("_")[1])
            except (IndexError, ValueError):
                return False, f"malformed_rollback_action:{action}"
            if depth < 1 or depth > self.max_window_k:
                return False, f"rollback_depth_out_of_bounds:{depth}"
            if depth > len(buffer.checkpoints):
                return False, f"rollback_depth_exceeds_history:{depth}>{len(buffer.checkpoints)}"
            target_cp = buffer.checkpoints[-depth]
            if target_cp.verification_status != "PASSED" or not getattr(target_cp, "eligible_for_recovery", False):
                return False, f"target_checkpoint_ineligible:{target_cp.verification_status}"

        if action == "REVISE_LAST" and int(state.get("consecutive_revisions", 0)) >= self.controller.max_consecutive_revisions:
            return False, "max_consecutive_revisions_exceeded"

        if action == "FULL_RESTART" and int(state.get("restart_count", 0)) >= self.controller.max_restarts:
            return False, "max_restarts_exceeded"

        return True, "valid"

    def execute_action(
        self,
        decision: RecoveryDecision,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Executes a validated recovery action and logs decision, execution, and result."""
        problem = state["problem"]
        problem_id = str(state["problem_id"])
        trajectory_id = str(state.get("trajectory_id", f"traj_{problem_id}"))
        turn_id = int(state.get("current_turn", 1))
        buffer: CheckpointBuffer = state["buffer"]
        tokens_before = int(state.get("current_token_count", 0))

        is_valid, val_reason = self.validate_action(decision, state)
        decision.is_valid = is_valid

        exec_status = "failed"
        discarded_turns = 0
        discarded_tokens = 0
        new_context = state.get("active_context", "")
        revision_prompt_addon = ""
        discarded_span_ids = state.get("discarded_span_ids")
        if not isinstance(discarded_span_ids, set):
            discarded_span_ids = set()

        current_cp = state.get("current_checkpoint")
        current_span_id = (
            getattr(current_cp, "checkpoint_id", None)
            or state.get("latest_turn_id")
            or f"{trajectory_id}_turn_{turn_id}"
        )
        latest_turn_tokens = int(state.get("latest_turn_tokens", 0))

        def _count_unique_discarded(items: List[tuple]) -> int:
            added = 0
            for span_id, tok in items:
                if span_id not in discarded_span_ids:
                    discarded_span_ids.add(span_id)
                    added += int(tok)
            return added

        if not is_valid:
            exec_status = f"rejected:{val_reason}"
        elif decision.action == "CONTINUE":
            exec_status = "succeeded"
        elif decision.action == "FINISH":
            exec_status = "succeeded"
        elif decision.action == "REVISE_LAST":
            latest_cp = buffer.get_latest()
            revision_prompt_addon = (
                f"Please revise your previous reasoning step carefully. "
                f"Reason for revision: {decision.reason}. "
                f"Correct any arithmetic or logical errors and provide a clearly marked final answer."
            )
            exec_status = "succeeded"
            if latest_cp:
                decision.checkpoint_id = latest_cp.checkpoint_id
        elif decision.action.startswith("ROLLBACK_"):
            depth = decision.rollback_depth or int(decision.action.split("_")[1])
            # Pass extra_discarded_tokens=0 so replay_engine only sums pre-action pruned checkpoints;
            # current turn is accounted for once below via unique span IDs.
            replay_res: ReplayResult = self.replay_engine.execute_rollback(
                problem=problem,
                problem_id=problem_id,
                buffer=buffer,
                rollback_depth=depth,
                latest_meta_directive=state.get("meta_directive", "Continue solving from verified checkpoint."),
                target_checkpoint_id=decision.checkpoint_id,
                extra_discarded_tokens=0,
                max_window_k=self.max_window_k,
            )
            if replay_res.success:
                exec_status = "succeeded"
                new_context = replay_res.reconstructed_context
                discarded_items = [
                    (c.checkpoint_id, c.token_count) for c in replay_res.discarded_checkpoints
                ]
                if latest_turn_tokens > 0:
                    discarded_items.append((current_span_id, latest_turn_tokens))
                discarded_turns = replay_res.discarded_turn_count + (1 if latest_turn_tokens > 0 else 0)
                discarded_tokens = _count_unique_discarded(discarded_items)
                decision.checkpoint_id = replay_res.checkpoint_id
            else:
                exec_status = f"failed:{replay_res.error_reason}"
        elif decision.action == "FULL_RESTART":
            discarded_items = [(c.checkpoint_id, c.token_count) for c in buffer.checkpoints]
            if latest_turn_tokens > 0:
                discarded_items.append((current_span_id, latest_turn_tokens))
            discarded_turns = len(buffer.checkpoints) + (1 if latest_turn_tokens > 0 else 0)
            discarded_tokens = _count_unique_discarded(discarded_items)
            buffer.clear()
            new_context = ""  # Wipe contaminated reasoning context completely
            exec_status = "succeeded"

        cp_status = "NOT_CHECKED"
        if decision.checkpoint_id:
            cp_obj = buffer.get_by_id(decision.checkpoint_id)
            if cp_obj:
                cp_status = cp_obj.verification_status

        event_record = {
            "problem_id": problem_id,
            "trajectory_id": trajectory_id,
            "turn_id": turn_id,
            "action": decision.action,
            "rollback_depth": decision.rollback_depth,
            "checkpoint_id": decision.checkpoint_id,
            "checkpoint_verification_status": cp_status,
            "features": decision.features,
            "decision_reason": decision.reason,
            "execution_status": exec_status,
            "discarded_turn_count": discarded_turns,
            "discarded_token_count": discarded_tokens,
            "restart_count": int(state.get("restart_count", 0)) + (1 if decision.action == "FULL_RESTART" and exec_status == "succeeded" else 0),
            "revision_count": int(state.get("consecutive_revisions", 0)) + (1 if decision.action == "REVISE_LAST" and exec_status == "succeeded" else 0),
            "tokens_before_action": tokens_before,
            "tokens_after_action": tokens_before,
            "latency": state.get("latest_turn_latency", 0.0),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.events.append(event_record)
        self._append_event_to_disk(event_record)

        return {
            "decision": decision.to_dict(),
            "execution_status": exec_status,
            "new_context": new_context,
            "revision_prompt_addon": revision_prompt_addon,
            "discarded_turn_count": discarded_turns,
            "discarded_token_count": discarded_tokens,
            "event": event_record,
        }

    def _append_event_to_disk(self, record: Dict[str, Any]):
        path = os.path.join(self.log_dir, "recovery_events.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

