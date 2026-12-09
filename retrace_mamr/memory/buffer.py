"""Bounded Episodic Checkpoint Buffer for ReTrace-MAMR (Phase 1 & Phase 4)."""

from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, timezone
from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
import logging

logger = logging.getLogger(__name__)


class CheckpointBuffer:
    """Maintains a bounded chronological window of episodic checkpoints (|M_t| <= K)."""

    def __init__(
        self,
        max_size: int = 3,
        w_confidence: float = 0.25,
        w_influence: float = 0.35,
        w_verification: float = 0.30,
        w_disagreement: float = 0.10,
        lambda_age: float = 0.05,
        problem_id: str = "default",
    ):
        if max_size < 1:
            raise ValueError(f"max_size (K) must be >= 1, got {max_size}")
        self.max_size = int(max_size)
        self.problem_id = str(problem_id)
        self.w_confidence = w_confidence
        self.w_influence = w_influence
        self.w_verification = w_verification
        self.w_disagreement = w_disagreement
        self.lambda_age = lambda_age

        self.checkpoints: List[EpisodicCheckpoint] = []
        self.all_history: List[EpisodicCheckpoint] = []  # Full audit log
        self.eviction_log: List[Dict[str, Any]] = []      # Explicit eviction event log

    def append(self, checkpoint: EpisodicCheckpoint) -> bool:
        """Appends a new checkpoint in chronological order, maintaining |M_t| <= K."""
        self.all_history.append(checkpoint)

        if not checkpoint.verification_passed:
            logger.debug("Checkpoint %s rejected by verifier", checkpoint.checkpoint_id)
            return False

        size_before = len(self.checkpoints)
        self.checkpoints.append(checkpoint)

        # Enforce memory budget |M_t| <= K (FIFO oldest-eviction policy)
        if len(self.checkpoints) > self.max_size:
            evicted = self.checkpoints.pop(0)
            event = {
                "event": "eviction",
                "reason": "capacity_exceeded",
                "policy": "FIFO_oldest",
                "problem_id": self.problem_id,
                "evicted_checkpoint_id": evicted.checkpoint_id,
                "evicted_turn_id": evicted.turn_index,
                "inserted_checkpoint_id": checkpoint.checkpoint_id,
                "k_max": self.max_size,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self.eviction_log.append(event)
            logger.info(
                "Evicted checkpoint %s (turn=%s) from problem=%s buffer (K=%d)",
                evicted.checkpoint_id,
                evicted.turn_index,
                self.problem_id,
                self.max_size,
            )

        size_after = len(self.checkpoints)
        logger.debug(
            "Buffer update | problem=%s inserted=%s size_before=%d size_after=%d K=%d",
            self.problem_id,
            checkpoint.checkpoint_id,
            size_before,
            size_after,
            self.max_size,
        )
        return True

    def get_by_id(self, checkpoint_id: str) -> Optional[EpisodicCheckpoint]:
        """Retrieves an active checkpoint by its ID, or None if not present."""
        for cp in self.checkpoints:
            if cp.checkpoint_id == checkpoint_id:
                return cp
        return None

    def get_latest(self) -> Optional[EpisodicCheckpoint]:
        """Retrieves the most recent checkpoint, or None if buffer is empty."""
        if not self.checkpoints:
            return None
        return self.checkpoints[-1]

    def get_recent(self, k: Optional[int] = None) -> List[EpisodicCheckpoint]:
        """Retrieves up to the most recent k checkpoints in chronological order."""
        if not self.checkpoints:
            return []
        if k is None or k >= len(self.checkpoints):
            return list(self.checkpoints)
        if k <= 0:
            return []
        return list(self.checkpoints[-k:])

    def get_eligible_checkpoints(self) -> List[EpisodicCheckpoint]:
        """Returns active checkpoints that are marked eligible for recovery (Phase 5)."""
        return [
            cp for cp in self.checkpoints
            if cp.verification_status == "PASSED" and getattr(cp, "eligible_for_recovery", False)
        ]

    def select_rollback_target(self, current_turn: int) -> Optional[Tuple[EpisodicCheckpoint, int, float]]:
        """Finds k* = argmax_k [S_k - lambda_age * age(k)].

        Returns (target_checkpoint, steps_back, penalized_score).
        """
        if not self.checkpoints:
            return None

        best_checkpoint = None
        best_score = -float("inf")
        best_steps_back = 1

        for idx, cp in enumerate(reversed(self.checkpoints)):
            steps_back = idx + 1
            age = max(1, current_turn - cp.turn_index)
            raw_score = cp.compute_score(
                w_confidence=self.w_confidence,
                w_influence=self.w_influence,
                w_verification=self.w_verification,
                w_disagreement=self.w_disagreement,
            )
            penalized_score = raw_score - (self.lambda_age * age)

            if penalized_score > best_score:
                best_score = penalized_score
                best_checkpoint = cp
                best_steps_back = steps_back

        return best_checkpoint, best_steps_back, best_score

    def rollback_to(self, checkpoint_id: str) -> List[EpisodicCheckpoint]:
        """Prunes the active buffer back to the specified checkpoint_id."""
        target_idx = None
        for i, cp in enumerate(self.checkpoints):
            if cp.checkpoint_id == checkpoint_id:
                target_idx = i
                break

        if target_idx is not None:
            discarded = self.checkpoints[target_idx + 1 :]
            self.checkpoints = self.checkpoints[: target_idx + 1]
            return discarded
        return []

    def clear(self):
        """Full restart: wipes the active buffer."""
        self.checkpoints.clear()

    def format_compact_progress(self) -> str:
        """Builds a condensed string of verified intermediate results."""
        if not self.checkpoints:
            return "No checkpoints recorded yet."

        lines = []
        for i, cp in enumerate(self.checkpoints, 1):
            eq_str = f" [Equations: {'; '.join(cp.equations)}]" if cp.equations else ""
            ans_str = f" [Sub-Answer: {cp.extracted_answer}]" if cp.extracted_answer else ""
            lines.append(
                f"Checkpoint #{i} (Turn {cp.turn_index}, Role: {cp.agent_role}, Status: {cp.verification_status}): "
                f"{cp.compact_summary}{eq_str}{ans_str}"
            )
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.checkpoints)
