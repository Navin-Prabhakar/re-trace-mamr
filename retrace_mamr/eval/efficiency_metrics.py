"""Phase 9: Efficiency and compute-cost metrics."""

from __future__ import annotations

from typing import Any, Dict, List


def compute_efficiency_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute token, turn, discarded-token, latency, and recovery-cost metrics."""
    n = len(results)
    if n == 0:
        return {
            "num_problems": 0,
            "avg_tokens_per_problem": 0.0,
            "avg_turns": 0.0,
            "avg_discarded_tokens": 0.0,
            "avg_discarded_token_ratio": 0.0,
            "avg_latency_s": 0.0,
            "avg_recovery_actions": 0.0,
            "token_cost_of_recovery": 0.0,
            "total_runtime_s": 0.0,
        }

    total_tokens = sum(int(r.get("total_tokens", 0)) for r in results)
    total_discarded = sum(int(r.get("discarded_tokens", 0)) for r in results)
    total_turns = sum(int(r.get("turns_executed", 0)) for r in results)
    total_latency = sum(float(r.get("inference_time_s", 0.0)) for r in results)
    total_rec_actions = sum(int(r.get("recovery_action_count", 0)) for r in results)

    ratios = [
        int(r.get("discarded_tokens", 0)) / max(1, int(r.get("total_tokens", 0)))
        for r in results
    ]

    return {
        "num_problems": n,
        "avg_tokens_per_problem": round(total_tokens / n, 2),
        "avg_turns": round(total_turns / n, 2),
        "avg_discarded_tokens": round(total_discarded / n, 2),
        "avg_discarded_token_ratio": round(sum(ratios) / n, 4),
        "avg_latency_s": round(total_latency / n, 4),
        "avg_recovery_actions": round(total_rec_actions / n, 2),
        "token_cost_of_recovery": round(
            total_discarded / max(1, total_rec_actions), 2
        )
        if total_rec_actions > 0
        else 0.0,
        "total_runtime_s": round(total_latency, 3),
    }
