"""Unit tests for Phase 4: Checkpoint Creation, Bounded Episodic Memory, and Persistence."""

import os
import json
import tempfile
import shutil
import unittest

from retrace_mamr.memory import (
    EpisodicCheckpoint,
    CheckpointBuilder,
    CheckpointBuffer,
    CheckpointStore,
)
from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline


class TestPhase4Memory(unittest.TestCase):
    """Covers all 17 Phase 4 test requirements on CPU using deterministic/mock outputs."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="retrace_p4_test_")
        self.builder = CheckpointBuilder(summary_max_chars=180, max_facts=4, max_equations=4)
        self.store = CheckpointStore(storage_dir=self.tmp_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_checkpoint_creation_and_required_metadata(self):
        """1 & 2: Checkpoint creation and required metadata fields."""
        cp = self.builder.build_checkpoint(
            problem_id="q1",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="Step 1: 15 * 10 = 150.\nStep 2: 15 * 2 = 30.\nTotal = 180.\n#### 180",
            meta_output="Break 15 * 12 into 15*10 + 15*2.",
            token_count=32,
            token_position=32,
        )
        self.assertEqual(cp.problem_id, "q1")
        self.assertEqual(cp.turn_id, 1)
        self.assertEqual(cp.agent_role, "reasoner")
        self.assertEqual(cp.answer_belief, "180")
        self.assertGreaterEqual(len(cp.equations), 1)
        self.assertGreaterEqual(len(cp.key_facts), 1)
        self.assertTrue(len(cp.summary) <= 180)
        self.assertEqual(cp.token_position, 32)
        self.assertEqual(cp.verification_status, "NOT_CHECKED")
        self.assertTrue(len(cp.created_at) > 0)

    def test_serialization_and_deserialization(self):
        """3 & 4: Checkpoint serialization and deserialization round-trip."""
        cp = self.builder.build_checkpoint(
            problem_id="q_ser",
            turn_id=2,
            agent_role="reasoner",
            reasoner_output="3 * x = 30 -> x = 10. \\boxed{10}",
            meta_output="Solve linear equation.",
            token_count=20,
            token_position=45,
        )
        payload = cp.to_dict()
        # Compact dict should not repeat raw_content
        self.assertNotIn("raw_content", payload)
        json_str = json.dumps(payload)
        restored = EpisodicCheckpoint.from_dict(json.loads(json_str))

        self.assertEqual(restored.checkpoint_id, cp.checkpoint_id)
        self.assertEqual(restored.problem_id, "q_ser")
        self.assertEqual(restored.turn_id, 2)
        self.assertEqual(restored.answer_belief, "10")
        self.assertEqual(restored.verification_status, "NOT_CHECKED")
        self.assertEqual(restored.token_position, 45)

    def test_chronological_ordering_and_capacity_k_variants(self):
        """5, 6, 7, 8, 9, 10: Chronological ordering and K=1, 2, 3, 5 behavior."""
        for k in (1, 2, 3, 5):
            buf = CheckpointBuffer(max_size=k, problem_id=f"p_k{k}")
            for t in range(1, 8):
                cp = self.builder.build_checkpoint(
                    problem_id=f"p_k{k}",
                    turn_id=t,
                    agent_role="reasoner",
                    reasoner_output=f"Step {t}: value = {t * 10}.",
                    token_count=10,
                    token_position=t * 10,
                )
                buf.append(cp)
                self.assertLessEqual(len(buf), k)

            self.assertEqual(len(buf), k)
            expected_turns = list(range(8 - k, 8))
            self.assertEqual([c.turn_id for c in buf.checkpoints], expected_turns)
            self.assertEqual(len(buf.eviction_log), 7 - k)
            self.assertEqual(len(buf.get_recent(2)), min(2, k))

    def test_retrieval_by_id_and_empty_buffer(self):
        """11 & 12: Checkpoint retrieval by ID and safe empty-buffer behavior."""
        buf = CheckpointBuffer(max_size=3, problem_id="q_empty")
        self.assertIsNone(buf.get_latest())
        self.assertEqual(buf.get_recent(3), [])
        self.assertIsNone(buf.get_by_id("missing"))
        self.assertIsNone(buf.select_rollback_target(current_turn=1))

        cp1 = self.builder.build_checkpoint("q_empty", 1, "reasoner", "x = 5")
        cp2 = self.builder.build_checkpoint("q_empty", 2, "reasoner", "y = 10")
        buf.append(cp1)
        buf.append(cp2)

        self.assertEqual(buf.get_by_id(cp1.checkpoint_id).turn_id, 1)
        self.assertEqual(buf.get_latest().checkpoint_id, cp2.checkpoint_id)
        self.assertIsNone(buf.get_by_id("nonexistent_id"))

    def test_multiple_problem_isolation_and_persistence(self):
        """13: Multiple problem isolation in memory and JSONL storage."""
        cp_a = self.builder.build_checkpoint("prob_A", 1, "reasoner", "Answer A is 42")
        cp_b = self.builder.build_checkpoint("prob_B", 1, "reasoner", "Answer B is 99")

        self.store.save_checkpoint(cp_a)
        self.store.save_checkpoint(cp_b)

        loaded_a = self.store.load_checkpoints("prob_A")
        loaded_b = self.store.load_checkpoints("prob_B")

        self.assertEqual(len(loaded_a), 1)
        self.assertEqual(len(loaded_b), 1)
        self.assertEqual(loaded_a[0].problem_id, "prob_A")
        self.assertEqual(loaded_b[0].problem_id, "prob_B")

    def test_corrupted_record_handling(self):
        """14: Safely skips corrupted JSONL lines while preserving valid checkpoints."""
        cp_valid = self.builder.build_checkpoint("q_corrupt", 1, "reasoner", "Final Answer: 7")
        path = self.store.save_checkpoint(cp_valid)

        with open(path, "a", encoding="utf-8") as f:
            f.write("{corrupted_json_without_closing_brace\n")
            f.write('{"not_a_checkpoint": true}\n')

        loaded = self.store.load_checkpoints("q_corrupt")
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].checkpoint_id, cp_valid.checkpoint_id)

    def test_missing_signals_not_fabricated(self):
        """15: Missing confidence, causal influence, and disagreement remain None."""
        cp = self.builder.build_checkpoint(
            problem_id="q_nosig",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="Result is 12.",
            meta_output="",  # No meta output -> disagreement unavailable
        )
        self.assertIsNone(cp.confidence)
        self.assertIsNone(cp.causal_influence)
        self.assertIsNone(cp.disagreement)
        self.assertEqual(cp.metadata["confidence_source"], "unavailable")
        self.assertEqual(cp.metadata["causal_influence_source"], "unavailable")

    def test_preservation_of_verification_status(self):
        """16: Verification status states persist through serialization/reload."""
        for status in ("NOT_CHECKED", "PENDING", "PASSED", "FAILED"):
            cp = self.builder.build_checkpoint(f"q_{status}", 1, "reasoner", "x = 1")
            cp.verification_status = status
            self.store.save_checkpoint(cp)
            reloaded = self.store.load_checkpoints(f"q_{status}")
            self.assertEqual(reloaded[0].verification_status, status)

    def test_pipeline_integration_observational(self):
        """17: Integration with TwoAgentPipeline (observational, preserves base behavior)."""
        mock_client = LLMClient(backend="mock")
        mock_client.register_mock_response(
            "Execute your reasoning step:",
            "15 * 10 = 150 and 15 * 2 = 30. Total = 180.\n#### 180",
        )
        pipeline = TwoAgentPipeline(
            client=mock_client,
            enable_memory=True,
            memory_k=3,
            memory_storage_dir=self.tmp_dir,
        )
        res = pipeline.solve_problem(
            question="What is 15 * 12?",
            question_id="int_1",
            reference_answer="180",
            final_answer="180",
        )
        self.assertTrue(res["is_correct"])
        self.assertEqual(res["extracted_answer"], "180")
        self.assertIn("checkpoint", res)
        self.assertEqual(res["buffer_size"], 1)
        self.assertTrue(os.path.exists(res["checkpoint_path"]))
        self.assertTrue(os.path.exists(res["raw_log_path"]))


if __name__ == "__main__":
    unittest.main()
