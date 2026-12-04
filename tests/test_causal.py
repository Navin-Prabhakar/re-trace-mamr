"""Unit tests for Shapley-inspired Causal Influence engine."""

import unittest
from retrace_mamr.causal.embeddings import StepEmbeddingModel
from retrace_mamr.causal.influence import CausalInfluenceEngine


class TestCausalInfluence(unittest.TestCase):

    def setUp(self):
        self.embedding_model = StepEmbeddingModel(cosine_threshold=0.85)
        self.engine = CausalInfluenceEngine(embedding_model=self.embedding_model)

    def test_cosine_similarity(self):
        vec_a = [1.0, 0.0, 0.0]
        vec_b = [1.0, 0.0, 0.0]
        vec_c = [0.0, 1.0, 0.0]

        self.assertAlmostEqual(self.embedding_model.cosine_similarity(vec_a, vec_b), 1.0)
        self.assertAlmostEqual(self.embedding_model.cosine_similarity(vec_a, vec_c), 0.0)

    def test_step_grouping_and_causal_influence(self):
        anchor = "Count the total number of letters in the word ELLIPSE."
        steps = [
            {"text": "Count total letters in the word ELLIPSE.", "delta_ell": 0.45},
            {"text": "Determine the number of letters in ELLIPSE.", "delta_ell": 0.55},
            {"text": "Evaluate the integral of x^2 dx from 0 to 1.", "delta_ell": -0.10},
        ]
        ci = self.engine.compute_step_causal_influence(anchor, steps)
        # The first two steps are semantically related, third is unrelated
        self.assertGreater(ci, 0.3)

    def test_standardize_signals(self):
        raw = [1.0, 2.0, 3.0, 4.0, 5.0]
        std_signals = self.engine.standardize_signals(raw)
        self.assertEqual(len(std_signals), 5)
        # Mean should be close to 0.0
        self.assertAlmostEqual(sum(std_signals) / len(std_signals), 0.0, places=5)

    def test_lazy_agent_detection(self):
        # Case 1: Lazy reasoner (ReMA failure mode)
        meta_high = [1.5, 2.0, 1.8]
        reasoner_lazy = [0.05, 0.02, 0.01]
        res_lazy = self.engine.compute_causal_balance(meta_high, reasoner_lazy)
        self.assertTrue(res_lazy["is_lazy_agent_detected"])

        # Case 2: Balanced collaboration (Dr. MAMR / ReTrace mode)
        reasoner_active = [1.2, 1.4, 1.6]
        res_balanced = self.engine.compute_causal_balance(meta_high, reasoner_active)
        self.assertFalse(res_balanced["is_lazy_agent_detected"])


if __name__ == "__main__":
    unittest.main()

