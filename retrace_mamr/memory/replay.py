"""Selective Replay and Context Reconstruction for ReTrace-MAMR (Phase 1 & Phase 6)."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.memory.buffer import CheckpointBuffer


@dataclass
class ReplayResult:
    """Structured outcome of executing a ROLLBACK(k) restoration."""

    success: bool
    checkpoint_id: Optional[str] = None
    problem_id: str = "default"
    rollback_depth: int = 0
    reconstructed_context: str = ""
    discarded_turn_count: int = 0
    discarded_token_count: int = 0
    restored_turn_index: int = 0
    restored_token_position: int = 0
    error_reason: Optional[str] = None
    discarded_checkpoint_ids: List[str] = field(default_factory=list)
    discarded_checkpoints: List[EpisodicCheckpoint] = field(default_factory=list)


class SelectiveReplayEngine:
    """Manages verified checkpoint restoration and selective suffix pruning."""

    def __init__(self, token_budget: int = 4096):
        self.token_budget = token_budget

    def execute_rollback(
        self,
        problem: str,
        problem_id: Any,
        buffer: CheckpointBuffer,
        rollback_depth: int,
        latest_meta_directive: str,
        target_checkpoint_id: Optional[str] = None,
        extra_discarded_tokens: int = 0,
        max_window_k: int = 3,
    ) -> ReplayResult:
        """Validates eligibility, prunes contaminated suffix, and builds clean replay context."""
        pid = str(problem_id)

        if buffer is None or len(buffer.checkpoints) == 0:
            return ReplayResult(success=False, problem_id=pid, error_reason="empty_checkpoint_buffer")

        if str(buffer.problem_id) != pid:
            return ReplayResult(
                success=False,
                problem_id=pid,
                error_reason=f"problem_id_mismatch:buffer={buffer.problem_id},requested={pid}",
            )

        if rollback_depth < 1 or rollback_depth > max_window_k:
            return ReplayResult(
                success=False,
                problem_id=pid,
                rollback_depth=rollback_depth,
                error_reason=f"invalid_rollback_depth:{rollback_depth}",
            )

        # Resolve target checkpoint (either explicit ID or k-th from the end)
        target_cp: Optional[EpisodicCheckpoint] = None
        if target_checkpoint_id is not None:
            target_cp = buffer.get_by_id(target_checkpoint_id)
            if target_cp is None:
                return ReplayResult(
                    success=False,
                    problem_id=pid,
                    checkpoint_id=target_checkpoint_id,
                    error_reason="checkpoint_not_found_in_buffer",
                )
        else:
            if rollback_depth > len(buffer.checkpoints):
                return ReplayResult(
                    success=False,
                    problem_id=pid,
                    rollback_depth=rollback_depth,
                    error_reason="rollback_depth_exceeds_history",
                )
            target_cp = buffer.checkpoints[-rollback_depth]

        # Enforce strict problem isolation
        if str(target_cp.problem_id) != pid:
            return ReplayResult(
                success=False,
                problem_id=pid,
                checkpoint_id=target_cp.checkpoint_id,
                error_reason=f"cross_problem_checkpoint_rejected:{target_cp.problem_id}!={pid}",
            )

        # Enforce strict Phase 5 verification & eligibility
        if target_cp.verification_status != "PASSED" or not getattr(target_cp, "eligible_for_recovery", False):
            return ReplayResult(
                success=False,
                problem_id=pid,
                checkpoint_id=target_cp.checkpoint_id,
                error_reason=f"ineligible_checkpoint_status:{target_cp.verification_status}",
            )

        # Prune contaminated suffix after target_cp
        discarded = buffer.rollback_to(target_cp.checkpoint_id)
        discarded_tokens = self.calculate_discarded_tokens(discarded, extra_turn_tokens=extra_discarded_tokens)
        reconstructed = self.reconstruct_context(
            problem=problem,
            target_checkpoint=target_cp,
            active_checkpoints=buffer.checkpoints,
            latest_meta_directive=latest_meta_directive,
            rollback_depth=rollback_depth,
        )

        return ReplayResult(
            success=True,
            checkpoint_id=target_cp.checkpoint_id,
            problem_id=pid,
            rollback_depth=rollback_depth,
            reconstructed_context=reconstructed,
            discarded_turn_count=len(discarded),
            discarded_token_count=discarded_tokens,
            restored_turn_index=target_cp.turn_index,
            restored_token_position=target_cp.token_offset,
            discarded_checkpoint_ids=[c.checkpoint_id for c in discarded],
            discarded_checkpoints=list(discarded),
        )

    def reconstruct_context(
        self,
        problem: str,
        target_checkpoint: EpisodicCheckpoint,
        active_checkpoints: List[EpisodicCheckpoint],
        latest_meta_directive: str,
        rollback_depth: int = 1,
    ) -> str:
        """Builds a standardized, compact replay context restoring up to target_checkpoint."""
        context_blocks = [
            "=== Verified Episodic Replay Context ===",
            f"Original Problem: {problem}",
            f"Rollback Metadata: Restored checkpoint '{target_checkpoint.checkpoint_id}' "
            f"(Turn {target_checkpoint.turn_index}, Depth={rollback_depth}, Role={target_checkpoint.agent_role})",
            "",
            "Verified Checkpoints Preserved:",
        ]

        for cp in active_checkpoints:
            eqs = f" | Equations: {', '.join(cp.equations)}" if cp.equations else ""
            facts = f" | Key Facts: {'; '.join(cp.key_facts[:3])}" if cp.key_facts else ""
            ans = f" | Value: {cp.extracted_answer}" if cp.extracted_answer else ""
            context_blocks.append(f"- Step {cp.turn_index}: {cp.compact_summary}{facts}{eqs}{ans}")
            if cp.checkpoint_id == target_checkpoint.checkpoint_id:
                break

        context_blocks.append("")
        context_blocks.append("Note: Contaminated reasoning after this checkpoint has been discarded.")
        context_blocks.append(f"New Reasoning Directive: {latest_meta_directive}")
        context_blocks.append("=== Resume Reasoning ===")

        return "\n".join(context_blocks)

    def calculate_discarded_tokens(
        self,
        discarded_checkpoints: List[EpisodicCheckpoint],
        extra_turn_tokens: int = 0,
    ) -> int:
        """Sums the discarded tokens across rejected turns."""
        tokens = sum(cp.token_count for cp in discarded_checkpoints)
        return tokens + extra_turn_tokens
