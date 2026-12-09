"""Metrics Aggregator for Deliberation, Recovery, and Token Efficiency."""

from typing import List, Dict, Any, Optional
import math


class RecoveryMetricsTracker:
    """Aggregates and computes primary and secondary evaluation metrics."""

    def __init__(self):
        self.total_problems = 0
        self.correct_problems = 0
        self.total_tokens_generated = 0
        self.total_tokens_discarded = 0
        self.total_turns = 0

        self.recovery_attempted_count = 0
        self.recovery_success_count = 0
        self.full_restart_count = 0
        self.rollback_counts: Dict[str, int] = {
            "ROLLBACK_1": 0,
            "ROLLBACK_2": 0,
            "ROLLBACK_3": 0,
            "REVISE_LAST": 0,
        }

        self.meta_causal_influences: List[float] = []
        self.reasoner_causal_influences: List[float] = []

    def record_episode(
        self,
        is_correct: bool,
        tokens_generated: int,
        tokens_discarded: int,
        turns_used: int,
        actions_taken: List[str],
        meta_ci: Optional[float] = None,
        reasoner_ci: Optional[float] = None,
    ):
        """Records metrics for an individual problem rollout."""
        self.total_problems += 1
        if is_correct:
            self.correct_problems += 1

        self.total_tokens_generated += tokens_generated
        self.total_tokens_discarded += tokens_discarded
        self.total_turns += turns_used

        # Check if recovery was used
        recovery_actions = [a for a in actions_taken if a.startswith("ROLLBACK") or a in ["REVISE_LAST", "FULL_RESTART"]]
        if recovery_actions:
            self.recovery_attempted_count += 1
            if is_correct:
                self.recovery_success_count += 1

        for act in actions_taken:
            if act in self.rollback_counts:
                self.rollback_counts[act] += 1
            elif act == "FULL_RESTART":
                self.full_restart_count += 1

        if meta_ci is not None:
            self.meta_causal_influences.append(meta_ci)
        if reasoner_ci is not None:
            self.reasoner_causal_influences.append(reasoner_ci)

    def summary(self) -> Dict[str, Any]:
        """Computes aggregated benchmark statistics."""
        pass_at_1 = (self.correct_problems / self.total_problems) * 100.0 if self.total_problems > 0 else 0.0
        discarded_ratio = (
            (self.total_tokens_discarded / max(1, self.total_tokens_generated)) * 100.0
        )
        recovery_success_rate = (
            (self.recovery_success_count / max(1, self.recovery_attempted_count)) * 100.0
            if self.recovery_attempted_count > 0
            else 0.0
        )
        avg_tokens = self.total_tokens_generated / max(1, self.total_problems)
        avg_turns = self.total_turns / max(1, self.total_problems)

        # Average rollback depth
        total_depth_steps = (
            self.rollback_counts.get("ROLLBACK_1", 0) * 1
            + self.rollback_counts.get("ROLLBACK_2", 0) * 2
            + self.rollback_counts.get("ROLLBACK_3", 0) * 3
        )
        total_rollbacks = sum(
            self.rollback_counts.get(k, 0) for k in ["ROLLBACK_1", "ROLLBACK_2", "ROLLBACK_3"]
        )
        mean_rollback_depth = total_depth_steps / max(1, total_rollbacks) if total_rollbacks > 0 else 0.0

        avg_meta_ci = sum(self.meta_causal_influences) / max(1, len(self.meta_causal_influences)) if self.meta_causal_influences else 0.0
        avg_reas_ci = sum(self.reasoner_causal_influences) / max(1, len(self.reasoner_causal_influences)) if self.reasoner_causal_influences else 0.0
        causal_ratio = avg_reas_ci / (avg_meta_ci + 1e-6)

        return {
            "total_problems": self.total_problems,
            "pass@1": round(pass_at_1, 2),
            "recovery_success_rate": round(recovery_success_rate, 2),
            "discarded_token_ratio": round(discarded_ratio, 2),
            "avg_tokens_per_problem": round(avg_tokens, 1),
            "avg_turns_per_problem": round(avg_turns, 2),
            "full_restarts": self.full_restart_count,
            "rollback_counts": self.rollback_counts,
            "mean_rollback_depth": round(mean_rollback_depth, 2),
            "avg_meta_ci": round(avg_meta_ci, 4),
            "avg_reasoner_ci": round(avg_reas_ci, 4),
            "causal_ratio": round(causal_ratio, 4),
        }


def compute_phase9_recovery_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Phase 9 recovery metrics strictly from executed trajectory logs."""
    n = len(results)
    if n == 0:
        return {
            "num_problems": 0,
            "pass_at_1": 0.0,
            "fraction_using_recovery": 0.0,
            "successful_recoveries": 0,
            "unsuccessful_recoveries": 0,
            "recovery_success_rate": 0.0,
            "full_restart_count": 0,
            "rollback_count": 0,
            "avg_rollback_depth": 0.0,
            "checkpoint_hit_rate": 0.0,
            "invalid_rollback_rate": 0.0,
            "revision_count": 0,
            "finish_action_frequency": 0.0,
        }

    correct = sum(1 for r in results if r.get("is_correct"))
    traj_using_rec = 0
    succ_rec = 0
    unsucc_rec = 0
    full_restarts = 0
    rollback_count = 0
    rollback_depth_sum = 0
    rollback_attempts = 0
    invalid_rollbacks = 0
    revisions = 0
    finish_count = 0
    eligible_turns = 0
    total_turns = 0

    for res in results:
        events = res.get("recovery_events") or []
        used_rec = False
        for ev in events:
            total_turns += 1
            act = str(ev.get("action") or "")
            status = str(ev.get("execution_status") or "")
            cp_status = str(ev.get("checkpoint_verification_status") or "")
            if cp_status == "PASSED":
                eligible_turns += 1

            if act == "FINISH":
                finish_count += 1
            elif act == "REVISE_LAST":
                used_rec = True
                revisions += 1
            elif act == "FULL_RESTART":
                used_rec = True
                full_restarts += 1
            elif act.startswith("ROLLBACK_"):
                used_rec = True
                rollback_attempts += 1
                if status == "succeeded":
                    rollback_count += 1
                    try:
                        rollback_depth_sum += int(act.split("_")[1])
                    except (IndexError, ValueError):
                        pass
                else:
                    invalid_rollbacks += 1

        if used_rec:
            traj_using_rec += 1
            if res.get("is_correct"):
                succ_rec += 1
            else:
                unsucc_rec += 1

    return {
        "num_problems": n,
        "pass_at_1": round(correct / n, 4),
        "fraction_using_recovery": round(traj_using_rec / n, 4),
        "successful_recoveries": succ_rec,
        "unsuccessful_recoveries": unsucc_rec,
        "recovery_success_rate": round(succ_rec / traj_using_rec, 4)
        if traj_using_rec > 0
        else 0.0,
        "full_restart_count": full_restarts,
        "rollback_count": rollback_count,
        "avg_rollback_depth": round(rollback_depth_sum / rollback_count, 4)
        if rollback_count > 0
        else 0.0,
        "checkpoint_hit_rate": round(eligible_turns / max(1, total_turns), 4),
        "invalid_rollback_rate": round(invalid_rollbacks / rollback_attempts, 4)
        if rollback_attempts > 0
        else 0.0,
        "revision_count": revisions,
        "finish_action_frequency": round(finish_count / max(1, total_turns), 4),
    }

