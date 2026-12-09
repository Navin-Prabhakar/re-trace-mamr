"""Unit tests for Recovery Rewards, Heuristic Controller, and Learned Policy."""

import unittest
from retrace_mamr.recovery.rewards import RecoveryRewardCalculator
from retrace_mamr.recovery.heuristic import HeuristicRecoveryController
from retrace_mamr.recovery.policy import LearnedRecoveryPolicy, ACTIONS
from retrace_mamr.memory.buffer import CheckpointBuffer
from retrace_mamr.memory.checkpoint import EpisodicCheckpoint


class TestRecoveryComponents(unittest.TestCase):

    def setUp(self):
        self.rewards = RecoveryRewardCalculator(
            eta_token_penalty=0.05,
            token_budget=4096,
            alpha_causal=0.1,
            beta_recovery=0.1,
        )
        self.heuristic = HeuristicRecoveryController()
        self.policy = LearnedRecoveryPolicy()
        self.buffer = CheckpointBuffer(max_size=3)

    def test_dr_mamr_restart_reward(self):
        # Case 1: Final is correct, restart increased likelihood of final -> +1
        r1 = self.rewards.compute_dr_mamr_restart_reward(is_final_correct=True, delta_ell=0.5, is_restart_called=True)
        self.assertEqual(r1, 1.0)

        # Case 2: Final is correct, restart decreased likelihood of final -> -1
        r2 = self.rewards.compute_dr_mamr_restart_reward(is_final_correct=True, delta_ell=-0.5, is_restart_called=True)
        self.assertEqual(r2, -1.0)

        # Case 3: Final is incorrect, restart decreased likelihood of wrong final -> +1
        r3 = self.rewards.compute_dr_mamr_restart_reward(is_final_correct=False, delta_ell=-0.5, is_restart_called=True)
        self.assertEqual(r3, 1.0)

        # Case 4: No restart issued -> 0.0
        r4 = self.rewards.compute_dr_mamr_restart_reward(is_final_correct=True, delta_ell=0.5, is_restart_called=False)
        self.assertEqual(r4, 0.0)

    def test_retrace_recovery_utility(self):
        # Correct, recovery used, discarded 200 tokens out of 4000
        # R_rec = 1 * 1 - 0.05 * (200 / 4096) = 1 - 0.00244 = 0.99756
        u1 = self.rewards.compute_retrace_recovery_utility(
            is_final_correct=True, recovery_used=True, discarded_tokens=200
        )
        self.assertAlmostEqual(u1, 0.99756, places=4)

        # Incorrect, discarded 1000 tokens
        # R_rec = 0 - 0.05 * (1000 / 4096) = -0.0122
        u2 = self.rewards.compute_retrace_recovery_utility(
            is_final_correct=False, recovery_used=True, discarded_tokens=1000
        )
        self.assertLess(u2, 0.0)

    def test_heuristic_controller_selective_rollback(self):
        # Add a verified checkpoint
        cp = EpisodicCheckpoint("cp_1", 1, "reasoner", "good derivation", "good derivation", verification_passed=True)
        self.buffer.append(cp)

        # Reasoner issued <restart>
        raw_output = {"is_restart": True, "output": "<restart> Decision: revise step."}
        features = {"verification_passed": 1.0, "has_finish_tag": 0.0, "turns_used_ratio": 0.3}

        # Instead of full restart, ReTrace heuristic should choose selective rollback!
        action = self.heuristic.select_action(features, self.buffer, raw_output, current_turn=2)
        self.assertTrue(action.startswith("ROLLBACK_"))

    def test_learned_policy_distribution(self):
        features = [1.0, 0.8, 0.1, 0.33, 1.0, 0.0, 0.0, 0.1, 0.16, 0.0]
        probs = self.policy.forward(features)

        self.assertEqual(len(probs), len(ACTIONS))
        self.assertAlmostEqual(sum(probs), 1.0, places=5)
        for p in probs:
            self.assertGreaterEqual(p, 0.0)


if __name__ == "__main__":
    unittest.main()

