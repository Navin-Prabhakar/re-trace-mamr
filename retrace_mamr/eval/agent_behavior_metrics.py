"""Phase 9: Multi-agent behavior metrics (causal influence & disagreement)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def compute_agent_behavior_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize causal influence, lazy-agent rate, and disagreement when available."""
    disagreements: List[float] = []
    causal_vals: List[float] = []
    before_recovery: List[float] = []
    after_recovery: List[float] = []

    for res in results:
        events = res.get("recovery_events") or []
        for idx, ev in enumerate(events):
            feats = ev.get("features") or {}
            dis = feats.get("disagreement_score")
            ci = feats.get("causal_influence")
            if dis is not None:
                disagreements.append(float(dis))
            if ci is not None:
                causal_vals.append(float(ci))
            act = str(ev.get("action") or "")
            if act in ("REVISE_LAST", "ROLLBACK_1", "ROLLBACK_2", "ROLLBACK_3", "FULL_RESTART"):
                if dis is not None:
                    before_recovery.append(float(dis))
                if idx + 1 < len(events):
                    next_dis = (events[idx + 1].get("features") or {}).get("disagreement_score")
                    if next_dis is not None:
                        after_recovery.append(float(next_dis))

    lazy_count = sum(1 for c in causal_vals if c < 0.15)
    dis_delta: Optional[float] = None
    if before_recovery and after_recovery:
        n_pair = min(len(before_recovery), len(after_recovery))
        dis_delta = round(
            sum(after_recovery[i] - before_recovery[i] for i in range(n_pair)) / n_pair,
            4,
        )

    return {
        "disagreement_mean": round(sum(disagreements) / len(disagreements), 4)
        if disagreements
        else None,
        "causal_influence_mean": round(sum(causal_vals) / len(causal_vals), 4)
        if causal_vals
        else None,
        "lazy_agent_frequency": round(lazy_count / len(causal_vals), 4)
        if causal_vals
        else None,
        "disagreement_change_after_recovery": dis_delta,
        "num_disagreement_samples": len(disagreements),
        "num_causal_samples": len(causal_vals),
    }
