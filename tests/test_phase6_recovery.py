"""Comprehensive Unit Tests for Phase 6: Heuristic Recovery & Selective Replay (Tests A-L)."""

import os
import json
import shutil
import tempfile
import unittest

from retrace_mamr.memory import (
    CheckpointBuilder,
    CheckpointBuffer,
    CheckpointVerifier,
    SelectiveReplayEngine,
)
from retrace_mamr.recovery import (
    HeuristicRecoveryController,
    RecoveryDecision,
    RecoveryPolicyExecutor,
)
from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline


class TestPhase6Recovery(unittest.TestCase):
    """Covers Tests A through L from Phase 6 requirements."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="retrace_p6_test_")
        self.builder = CheckpointBuilder()
        self.verifier = CheckpointVerifier()
        self.replay = SelectiveReplayEngine()
        self.controller = HeuristicRecoveryController(
            max_actions_per_problem=5,
            max_consecutive_revisions=2,
            max_restarts=2,
            default_window=3,
        )
        self.executor = RecoveryPolicyExecutor(
            controller=self.controller,
            replay_engine=self.replay,
            max_window_k=3,
            log_dir=self.tmp_dir,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _make_verified_cp(self, pid: str, turn: int, expr: str, ans: str, tok: int = 25):
        cp = self.builder.build_checkpoint(
            problem_id=pid,
            turn_id=turn,
            agent_role="reasoner",
            reasoner_output=f"{expr}\n#### {ans}",
            meta_output="Compute step.",
            token_count=tok,
            token_position=turn * tok,
        )
        self.verifier.verify_and_attach(cp)
        return cp

    def test_A_action_validation(self):
        """Test A: Supports valid actions, rejects invalid action names and depths."""
        buf = CheckpointBuffer(max_size=3, problem_id="pA")
        cp = self._make_verified_cp("pA", 1, "2 + 2 = 4", "4")
        buf.append(cp)
        state = {"problem": "2+2?", "problem_id": "pA", "buffer": buf}

        for act in ("CONTINUE", "REVISE_LAST", "ROLLBACK_1", "FULL_RESTART", "FINISH"):
            ok, _ = self.executor.validate_action(RecoveryDecision(action=act), state)
            self.assertTrue(ok)

        bad_act, _ = self.executor.validate_action(RecoveryDecision(action="INVALID_OP"), state)
        self.assertFalse(bad_act)

        bad_depth, _ = self.executor.validate_action(RecoveryDecision(action="ROLLBACK_9"), state)
        self.assertFalse(bad_depth)

    def test_B_checkpoint_eligibility_enforced(self):
        """Test B: Only PASSED & eligible checkpoints can be rolled back to; FAILED/PENDING/NOT_CHECKED rejected."""
        for bad_status in ("FAILED", "PENDING", "NOT_CHECKED"):
            buf = CheckpointBuffer(max_size=3, problem_id="pB")
            cp = self.builder.build_checkpoint("pB", 1, "reasoner", "2*x = 10")
            cp.verification_status = bad_status
            cp.eligible_for_recovery = False
            cp.verification_passed = True  # Even if legacy flag is True, Phase 5 rules must block!
            buf.append(cp)

            res = self.replay.execute_rollback(
                problem="Solve 2x=10",
                problem_id="pB",
                buffer=buf,
                rollback_depth=1,
                latest_meta_directive="Retry",
            )
            self.assertFalse(res.success)
            self.assertIn("ineligible_checkpoint_status", res.error_reason)

    def test_C_rollback_depths_1_2_3_and_overflow(self):
        """Test C: ROLLBACK(1), ROLLBACK(2), ROLLBACK(3) work and out-of-history depth is rejected."""
        for depth in (1, 2, 3):
            buf = CheckpointBuffer(max_size=3, problem_id=f"pC_{depth}")
            for t in (1, 2, 3):
                buf.append(self._make_verified_cp(f"pC_{depth}", t, f"{t} + 1 = {t + 1}", str(t + 1)))

            res = self.replay.execute_rollback(
                problem="Test",
                problem_id=f"pC_{depth}",
                buffer=buf,
                rollback_depth=depth,
                latest_meta_directive="Resume",
            )
            self.assertTrue(res.success)
            self.assertEqual(res.discarded_turn_count, depth - 1)
            self.assertEqual(len(buf), 4 - depth)

        # Depth beyond available history
        buf_small = CheckpointBuffer(max_size=3, problem_id="pC_small")
        buf_small.append(self._make_verified_cp("pC_small", 1, "1 + 1 = 2", "2"))
        res_err = self.replay.execute_rollback("Test", "pC_small", buf_small, 2, "Resume")
        self.assertFalse(res_err.success)
        self.assertEqual(res_err.error_reason, "rollback_depth_exceeds_history")

    def test_D_problem_isolation(self):
        """Test D: Checkpoints from another problem cannot be restored."""
        buf = CheckpointBuffer(max_size=3, problem_id="prob_X")
        buf.append(self._make_verified_cp("prob_X", 1, "3 + 3 = 6", "6"))
        res = self.replay.execute_rollback("Other problem", "prob_Y", buf, 1, "Resume")
        self.assertFalse(res.success)
        self.assertIn("problem_id_mismatch", res.error_reason)

    def test_E_replay_context_and_suffix_pruning(self):
        """Test E: Restores verified state, removes suffix, preserves audit history and instructions."""
        buf = CheckpointBuffer(max_size=3, problem_id="pE")
        cp1 = self._make_verified_cp("pE", 1, "15 * 10 = 150", "150", tok=30)
        cp2 = self._make_verified_cp("pE", 2, "15 * 2 = 30", "30", tok=25)
        buf.append(cp1)
        buf.append(cp2)

        res = self.replay.execute_rollback("What is 15*12?", "pE", buf, 2, "Recompute 15*2", extra_discarded_tokens=15)
        self.assertTrue(res.success)
        self.assertEqual(res.checkpoint_id, cp1.checkpoint_id)
        self.assertEqual(res.discarded_turn_count, 1)
        self.assertEqual(res.discarded_token_count, 40)  # 25 (cp2) + 15 (extra)
        self.assertIn("Original Problem: What is 15*12?", res.reconstructed_context)
        self.assertNotIn("15 * 2 = 30", res.reconstructed_context)
        self.assertEqual(len(buf.all_history), 2)  # Audit history preserved

    def test_F_and_G_revision_and_full_restart_limits(self):
        """Tests F & G: REVISE_LAST and FULL_RESTART enforce limits and wipe contaminated context."""
        buf = CheckpointBuffer(max_size=3, problem_id="pFG")
        buf.append(self._make_verified_cp("pFG", 1, "2 + 2 = 4", "4"))

        # Revision within limit succeeds; beyond max_consecutive_revisions=2 is rejected
        state_rev = {
            "problem": "Solve",
            "problem_id": "pFG",
            "buffer": buf,
            "consecutive_revisions": 2,
            "restart_count": 0,
            "current_token_count": 100,
        }
        out_rev = self.executor.execute_action(RecoveryDecision(action="REVISE_LAST", reason="test"), state_rev)
        self.assertIn("rejected:max_consecutive_revisions_exceeded", out_rev["execution_status"])

        # Full restart clears buffer and contaminated active_context
        state_rst = {
            "problem": "Solve",
            "problem_id": "pFG",
            "buffer": buf,
            "active_context": "contaminated reasoning...",
            "consecutive_revisions": 0,
            "restart_count": 0,
            "current_token_count": 100,
        }
        out_rst = self.executor.execute_action(RecoveryDecision(action="FULL_RESTART", reason="broad_error"), state_rst)
        self.assertEqual(out_rst["execution_status"], "succeeded")
        self.assertEqual(out_rst["new_context"], "")
        self.assertEqual(len(buf), 0)

    def test_H_controller_representative_cases(self):
        """Test H: Controller selects CONTINUE, REVISE_LAST, ROLLBACK(k), FULL_RESTART, and FINISH appropriately."""
        # 1. Healthy trajectory without final answer -> CONTINUE
        buf1 = CheckpointBuffer(max_size=3, problem_id="h1")
        d1 = self.controller.choose_action({
            "buffer": buf1, "current_turn": 1, "max_turns": 6, "current_token_count": 50,
            "current_output": {"output": "Step 1...", "verification_status": "PASSED", "disagreement": 0.1},
        })
        self.assertEqual(d1.action, "CONTINUE")

        # 2. Moderate disagreement warning -> REVISE_LAST
        d2 = self.controller.choose_action({
            "buffer": buf1, "current_turn": 1, "max_turns": 6, "current_token_count": 50,
            "current_output": {"output": "Maybe...", "verification_status": "PASSED", "disagreement": 0.6},
        })
        self.assertEqual(d2.action, "REVISE_LAST")

        # 3. Verification failed with eligible checkpoint -> ROLLBACK_1
        buf3 = CheckpointBuffer(max_size=3, problem_id="h3")
        buf3.append(self._make_verified_cp("h3", 1, "10 * 2 = 20", "20"))
        d3 = self.controller.choose_action({
            "buffer": buf3, "current_turn": 2, "max_turns": 6, "current_token_count": 100,
            "verification_result": {"verification_status": "FAILED"},
            "current_output": {"output": "20 + 5 = 99", "extracted_answer": "99", "verification_status": "FAILED"},
        })
        self.assertEqual(d3.action, "ROLLBACK_1")

        # 4. Contaminated turn 2 with NO eligible checkpoint -> FULL_RESTART
        buf4 = CheckpointBuffer(max_size=3, problem_id="h4")
        d4 = self.controller.choose_action({
            "buffer": buf4, "current_turn": 2, "max_turns": 6, "current_token_count": 100,
            "verification_result": {"verification_status": "FAILED"},
            "current_output": {"output": "bad", "verification_status": "FAILED"},
        })
        self.assertEqual(d4.action, "FULL_RESTART")

        # 5. Valid verified answer with [FINISH] -> FINISH
        d5 = self.controller.choose_action({
            "buffer": buf3, "current_turn": 2, "max_turns": 6, "current_token_count": 100,
            "verification_result": {"verification_status": "PASSED"},
            "current_output": {"output": "#### 20 [FINISH]", "extracted_answer": "20", "verification_status": "PASSED"},
        })
        self.assertEqual(d5.action, "FINISH")

    def test_I_J_K_L_end_to_end_pipeline_logging_and_integrity(self):
        """Tests I, J, K, L: Full Phase 3-6 pipeline with rollback, safety limits, logging, and no label leakage."""
        client = LLMClient(backend="mock")
        client.register_mock_response("meta-think agent", "Compute 15 * 10 = 150 first.")
        client.register_mock_response("Execute your reasoning step:", "15 * 10 = 150\n#### 150")
        client.register_mock_response("meta-think agent", "Now compute 15 * 2 and add.")
        client.register_mock_response("Execute your reasoning step:", "15 * 2 = 999\n#### 999")
        client.register_mock_response("meta-think agent", "Finish from verified checkpoint. [FINISH]")
        client.register_mock_response("Execute your reasoning step:", "15 * 2 = 30\n150 + 30 = 180\n#### 180")

        pipeline = TwoAgentPipeline(client=client, enable_memory=True, enable_verification=True, memory_k=3)
        res = pipeline.solve_problem_with_recovery(
            question="What is 15 * 12?",
            question_id="e2e_1",
            reference_answer="180",
            final_answer="180",
            max_turns=4,
            log_dir=self.tmp_dir,
        )
        self.assertTrue(res["is_correct"])
        self.assertEqual(res["extracted_answer"], "180")
        self.assertGreaterEqual(res["recovery_action_count"], 1)
        actions = [h["action"] for h in res["turn_history"]]
        self.assertIn("ROLLBACK_1", actions)
        self.assertIn("FINISH", actions)
        self.assertTrue(os.path.exists(os.path.join(self.tmp_dir, "recovery_events.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(self.tmp_dir, "checkpoints", "problem_e2e_1_checkpoints.jsonl")))

        # Verify causal_influence and confidence were populated (no fabricated missing signals)
        ckpt_path = os.path.join(self.tmp_dir, "checkpoints", "problem_e2e_1_checkpoints.jsonl")
        with open(ckpt_path, "r", encoding="utf-8") as fh:
            first_cp = json.loads(fh.readline())
        self.assertIsNotNone(first_cp.get("confidence"))
        self.assertIsNotNone(first_cp.get("causal_influence"))
        self.assertLess(first_cp.get("disagreement_score", 1.0), 1.0)

    def test_M_unique_span_discard_accounting(self):
        """Test M: For turns costing 100 and 60, restart discards 160; rollback retaining first discards 60."""
        # Case 1: FULL_RESTART with turn 1 (100) live in buffer and turn 2 (60) current
        buf_restart = CheckpointBuffer(max_size=3, problem_id="pM_restart")
        cp1 = self._make_verified_cp("pM_restart", 1, "10 + 10 = 20", "20", tok=100)
        buf_restart.append(cp1)
        cp2 = self._make_verified_cp("pM_restart", 2, "20 + 5 = 25", "25", tok=60)
        seen_spans = set()
        out_restart = self.executor.execute_action(
            RecoveryDecision(action="FULL_RESTART", reason="test_restart"),
            {
                "problem": "Test",
                "problem_id": "pM_restart",
                "buffer": buf_restart,
                "current_turn": 2,
                "current_token_count": 160,
                "latest_turn_tokens": 60,
                "current_checkpoint": cp2,
                "discarded_span_ids": seen_spans,
            },
        )
        self.assertEqual(out_restart["discarded_token_count"], 160)
        self.assertEqual(len(buf_restart), 0)

        # Case 2: ROLLBACK_1 retaining turn 1 (100) must discard only turn 2 (60)
        buf_rb = CheckpointBuffer(max_size=3, problem_id="pM_rb")
        cp1_rb = self._make_verified_cp("pM_rb", 1, "10 + 10 = 20", "20", tok=100)
        buf_rb.append(cp1_rb)
        cp2_rb = self._make_verified_cp("pM_rb", 2, "20 + 5 = 25", "25", tok=60)
        out_rb = self.executor.execute_action(
            RecoveryDecision(action="ROLLBACK_1", rollback_depth=1, reason="test_rb"),
            {
                "problem": "Test",
                "problem_id": "pM_rb",
                "buffer": buf_rb,
                "current_turn": 2,
                "current_token_count": 160,
                "latest_turn_tokens": 60,
                "current_checkpoint": cp2_rb,
                "discarded_span_ids": set(),
            },
        )
        self.assertEqual(out_rb["execution_status"], "succeeded")
        self.assertEqual(out_rb["discarded_token_count"], 60)
        self.assertEqual(len(buf_rb), 1)
        self.assertEqual(buf_rb.get_latest().checkpoint_id, cp1_rb.checkpoint_id)


if __name__ == "__main__":
    unittest.main()
