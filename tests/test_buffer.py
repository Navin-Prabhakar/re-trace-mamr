"""Unit tests for EpisodicCheckpoint and CheckpointBuffer."""

import unittest
from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.memory.buffer import CheckpointBuffer


class TestCheckpointBuffer(unittest.TestCase):

    def setUp(self):
        self.buffer = CheckpointBuffer(
            max_size=3,
            w_confidence=0.25,
            w_influence=0.35,
            w_verification=0.30,
            w_disagreement=0.10,
            lambda_age=0.05,
        )

    def test_checkpoint_score_computation(self):
        cp = EpisodicCheckpoint(
            checkpoint_id="cp_1",
            turn_index=1,
            agent_role="reasoner",
            raw_content="step 1 derivation",
            compact_summary="summary 1",
            confidence=0.8,
            causal_influence=0.5,
            verification_passed=True,
            disagreement_score=0.1,
        )
        # S_1 = 0.25*0.8 + 0.35*0.5 + 0.30*1.0 - 0.10*0.1 = 0.20 + 0.175 + 0.30 - 0.01 = 0.665
        score = cp.compute_score()
        self.assertAlmostEqual(score, 0.665, places=3)

    def test_bounded_capacity_sliding_window(self):
        for i in range(1, 6):
            cp = EpisodicCheckpoint(
                checkpoint_id=f"cp_{i}",
                turn_index=i,
                agent_role="reasoner",
                raw_content=f"content {i}",
                compact_summary=f"summary {i}",
                verification_passed=True,
            )
            self.buffer.append(cp)

        # Buffer capacity is 3: should only contain cp_3, cp_4, cp_5
        self.assertEqual(len(self.buffer), 3)
        self.assertEqual(self.buffer.checkpoints[0].checkpoint_id, "cp_3")
        self.assertEqual(self.buffer.checkpoints[-1].checkpoint_id, "cp_5")

    def test_rollback_target_selection(self):
        # Add high-quality earlier checkpoint and low-quality later checkpoint
        cp_early = EpisodicCheckpoint(
            checkpoint_id="cp_good",
            turn_index=2,
            agent_role="reasoner",
            raw_content="clean derivation",
            compact_summary="clean derivation",
            confidence=0.95,
            causal_influence=0.8,
            verification_passed=True,
            disagreement_score=0.0,
        )
        cp_late = EpisodicCheckpoint(
            checkpoint_id="cp_shaky",
            turn_index=4,
            agent_role="reasoner",
            raw_content="shaky step",
            compact_summary="shaky step",
            confidence=0.4,
            causal_influence=0.1,
            verification_passed=True,
            disagreement_score=0.6,
        )

        self.buffer.append(cp_early)
        self.buffer.append(cp_late)

        # Target selection from current_turn = 5
        target, steps_back, score = self.buffer.select_rollback_target(current_turn=5)
        self.assertIsNotNone(target)
        self.assertEqual(target.checkpoint_id, "cp_good")

    def test_pruning_on_rollback(self):
        cp1 = EpisodicCheckpoint("c1", 1, "reasoner", "r1", "s1", verification_passed=True)
        cp2 = EpisodicCheckpoint("c2", 2, "reasoner", "r2", "s2", verification_passed=True)
        cp3 = EpisodicCheckpoint("c3", 3, "reasoner", "r3", "s3", verification_passed=True)

        self.buffer.append(cp1)
        self.buffer.append(cp2)
        self.buffer.append(cp3)

        # Rollback to c2
        discarded = self.buffer.rollback_to("c2")
        self.assertEqual(len(discarded), 1)
        self.assertEqual(discarded[0].checkpoint_id, "c3")
        self.assertEqual(len(self.buffer), 2)
        self.assertEqual(self.buffer.checkpoints[-1].checkpoint_id, "c2")


if __name__ == "__main__":
    unittest.main()

