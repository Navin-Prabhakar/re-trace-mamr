"""Stage C/D Cost-Aware Action-Value Controller (M7 ReTrace).

Shared by offline training (`scripts/train_action_value_controller.py`) and
online serving (`retrace_mamr/agents/pipeline.py`) to guarantee exact
feature and architecture parity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from retrace_mamr.recovery.features import CONTROLLER_FEATURE_ORDER
from retrace_mamr.recovery.heuristic import RecoveryDecision

BRANCH_ACTIONS = ("STOP", "CONTINUE", "REVISE_LAST", "ROLLBACK_1", "FULL_RESTART")
ACTION_TO_IDX = {a: i for i, a in enumerate(BRANCH_ACTIONS)}

# Features that are non-constant, non-null, and pre/post-append invariant
# between Stage C `train500` branches and Stage D online `pipeline.py` serving.
PARITY6_FEATURES: Tuple[str, ...] = (
    "disagreement_score",
    "checkpoint_verification_status",
    "checkpoint_eligibility",
    "recent_error_flag",
    "has_valid_answer",
    "token_usage_before_action",
)

FEATURE_SUBSETS: Dict[str, Optional[Tuple[str, ...]]] = {
    "full": None,
    "parity6": PARITY6_FEATURES,
}


class ActionValueMLP(nn.Module):
    """Two-hidden-layer MLP [32, 16] scoring (state, action) utility."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def encode_state_features(
    sf: Optional[Dict[str, Any]],
    prefix_correct: bool = False,
    feature_subset: Optional[Tuple[str, ...]] = None,
) -> List[float]:
    """Encodes the canonical state features (or a named subset) with missingness flags."""
    if not sf:
        return [1.0 if prefix_correct else 0.0]
    keys = feature_subset if feature_subset is not None else CONTROLLER_FEATURE_ORDER
    vec: List[float] = []
    for key in keys:
        val = sf.get(key)
        if key == "checkpoint_verification_status":
            s = str(val or "NOT_CHECKED").upper()
            vec.append(1.0 if s == "PASSED" else (-1.0 if s == "FAILED" else 0.0))
        elif isinstance(val, bool):
            vec.append(1.0 if val else 0.0)
        elif val is None:
            vec.append(0.0)
            vec.append(1.0)
        else:
            f = float(val)
            if key in ("token_usage_before_action", "checkpoint_token_savings_estimate"):
                f = min(1.0, f / 4096.0)
            elif key in ("turn_index", "max_turns", "remaining_turns"):
                f = f / 10.0
            vec.append(f)
            if key in (
                "disagreement_score",
                "causal_influence",
                "checkpoint_confidence",
                "latest_checkpoint_age",
                "answer_stability",
                "token_usage_before_action",
                "checkpoint_token_savings_estimate",
            ):
                vec.append(0.0)
    return vec


def encode_state_action(
    state_row: Dict[str, Any],
    action: str,
    feature_subset: Optional[Tuple[str, ...]] = None,
) -> List[float]:
    """Builds deterministic numeric input vector for (state, action)."""
    state_vec = encode_state_features(
        state_row.get("state_features"),
        bool(state_row.get("prefix_correct", False)),
        feature_subset=feature_subset,
    )
    action_oh = [1.0 if a == action else 0.0 for a in BRANCH_ACTIONS]
    return state_vec + action_oh


class ActionValueController:
    """Online serving wrapper for the Stage C trained ActionValueMLP (M7 ReTrace)."""

    def __init__(
        self,
        model: ActionValueMLP,
        tau: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
        feature_subset: Optional[Tuple[str, ...]] = None,
    ):
        self.model = model
        self.model.eval()
        self.tau = float(tau)
        self.metadata = metadata or {}
        if feature_subset is not None:
            self.feature_subset: Optional[Tuple[str, ...]] = tuple(feature_subset)
        else:
            raw_sub = self.metadata.get("feature_subset")
            self.feature_subset = tuple(raw_sub) if raw_sub else None

    @classmethod
    def load(cls, checkpoint_dir: str | Path) -> "ActionValueController":
        cdir = Path(checkpoint_dir)
        meta_path = cdir / "value_controller_metadata.json"
        ckpt_path = cdir / "value_controller.pt"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        best_cfg = meta.get("best_config", {})
        tau = float(best_cfg.get("tau", 0.0))
        raw_sub = meta.get("feature_subset")
        feature_subset = tuple(raw_sub) if raw_sub else None

        state_dict = torch.load(ckpt_path, map_location="cpu")
        first_weight = state_dict["net.0.weight"]
        input_dim = int(first_weight.shape[1])
        model = ActionValueMLP(input_dim)
        model.load_state_dict(state_dict)
        return cls(model=model, tau=tau, metadata=meta, feature_subset=feature_subset)

    def select_recovery_decision(
        self,
        lc_features: Dict[str, Any],
        state: Dict[str, Any],
        executor: Any,
        fallback_controller: Optional[Any] = None,
    ) -> Tuple[RecoveryDecision, Dict[str, Any]]:
        """Scores feasible actions and intervenes only when Gain(s, a) > tau."""
        has_valid_answer = bool(lc_features.get("has_valid_answer", 0.0))
        eligible_rb1 = bool(lc_features.get("eligible_depths_mask_1", 0))
        restart_count = int(state.get("restart_count", 0))
        max_restarts = int(getattr(getattr(executor, "controller", None), "max_restarts", 2))
        consec_rev = int(state.get("consecutive_revisions", 0))
        max_rev = int(getattr(getattr(executor, "controller", None), "max_consecutive_revisions", 2))

        feasible: List[str] = ["CONTINUE"]
        if has_valid_answer:
            feasible.append("STOP")
        if consec_rev < max_rev:
            feasible.append("REVISE_LAST")
        if eligible_rb1:
            feasible.append("ROLLBACK_1")
        if restart_count < max_restarts:
            feasible.append("FULL_RESTART")

        row_stub = {"state_features": lc_features, "prefix_correct": has_valid_answer}
        with torch.no_grad():
            x = torch.tensor(
                [encode_state_action(row_stub, a, feature_subset=self.feature_subset) for a in BRANCH_ACTIONS],
                dtype=torch.float32,
            )
            all_q = {a: float(v) for a, v in zip(BRANCH_ACTIONS, self.model(x).tolist())}

        q_stop = all_q.get("STOP", 0.0)
        non_stop = [(a, all_q[a] - q_stop) for a in feasible if a != "STOP"]
        best_a, best_gain = max(non_stop, key=lambda item: item[1]) if non_stop else ("CONTINUE", 0.0)

        if has_valid_answer and best_gain <= self.tau:
            chosen_branch = "STOP"
        else:
            chosen_branch = best_a

        mapped_action = "FINISH" if chosen_branch == "STOP" else chosen_branch
        cp_id = None
        rb_depth = None
        if mapped_action == "ROLLBACK_1":
            rb_depth = 1
            elig = state["buffer"].get_eligible_checkpoints() if state.get("buffer") is not None else []
            if elig:
                cp_id = elig[-1].checkpoint_id
            else:
                mapped_action = "CONTINUE"

        decision = RecoveryDecision(
            action=mapped_action,
            rollback_depth=rb_depth,
            checkpoint_id=cp_id,
            reason=f"m7_value_gate(gain={best_gain:+.4f},tau={self.tau:.4f})",
            baseline_mode="m7_retrace",
        )
        audit = {
            "predicted_values": {k: round(v, 5) for k, v in all_q.items()},
            "feasible_actions": feasible,
            "best_gain_over_stop": round(best_gain, 5),
            "tau": self.tau,
            "chosen_action": mapped_action,
            "fallback_applied": False,
        }
        return decision, audit
