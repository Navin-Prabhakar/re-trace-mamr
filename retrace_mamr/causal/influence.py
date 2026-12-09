"""Shapley-inspired Causal Influence Engine following Dr. MAMR (ICLR 2026)."""

from typing import List, Dict, Any, Optional
import math
from retrace_mamr.causal.embeddings import StepEmbeddingModel


class CausalInfluenceEngine:
    """Computes Shapley-inspired causal credit across multi-turn reasoning steps."""

    def __init__(
        self,
        embedding_model: Optional[StepEmbeddingModel] = None,
        cosine_threshold: float = 0.90,
    ):
        self.embedding_model = embedding_model or StepEmbeddingModel(cosine_threshold=cosine_threshold)
        self.cosine_threshold = cosine_threshold

    def compute_step_causal_influence(
        self,
        anchor_step: str,
        all_rollout_steps: List[Dict[str, Any]],
    ) -> float:
        """Calculates Shapley-inspired CI(s_{i,t}) by averaging delta_ell over semantic group G_S.

        all_rollout_steps should contain dicts with 'text', 'delta_ell', and optional 'role'.
        """
        candidate_texts = [step["text"] for step in all_rollout_steps]
        group_indices = self.embedding_model.group_similar_steps(anchor_step, candidate_texts)

        if not group_indices:
            return 0.0

        total_delta = sum(all_rollout_steps[idx].get("delta_ell", 0.0) for idx in group_indices)
        return float(total_delta / len(group_indices))

    def standardize_signals(self, raw_signals: List[float]) -> List[float]:
        """Min-max rescales to [-1, 1] then standardizes with mean 0, variance 1.

        Matches Dr. MAMR Section 5.3 normalization procedure.
        """
        if not raw_signals:
            return []
        min_v = min(raw_signals)
        max_v = max(raw_signals)

        if math.isclose(max_v, min_v, abs_tol=1e-8):
            return [0.0] * len(raw_signals)

        # 1. Min-max scale to [-1, 1]
        rescaled = [2.0 * ((v - min_v) / (max_v - min_v)) - 1.0 for v in raw_signals]

        # 2. Z-score standardize
        mean_v = sum(rescaled) / len(rescaled)
        var_v = sum((x - mean_v) ** 2 for x in rescaled) / len(rescaled)
        std_v = math.sqrt(var_v) if var_v > 1e-8 else 1.0

        return [(x - mean_v) / std_v for x in rescaled]

    def compute_causal_balance(
        self,
        meta_influences: List[float],
        reasoning_influences: List[float],
    ) -> Dict[str, float]:
        """Assesses balance of influence to detect lazy-agent collapse.

        In ReMA, reasoning influence drops toward zero while meta dominates.
        In Dr. MAMR and ReTrace, both maintain balanced non-trivial contributions.
        """
        avg_meta = sum(meta_influences) / len(meta_influences) if meta_influences else 0.0
        avg_reasoner = sum(reasoning_influences) / len(reasoning_influences) if reasoning_influences else 0.0

        ratio = avg_reasoner / (avg_meta + 1e-6)
        is_lazy = avg_reasoner < 0.15 * (avg_meta + 1e-6)

        return {
            "avg_meta_influence": avg_meta,
            "avg_reasoner_influence": avg_reasoner,
            "influence_ratio": ratio,
            "is_lazy_agent_detected": is_lazy,
        }

