"""Comprehensive Unit Tests for Phase 5: Checkpoint Verification & Eligibility (Tests A-O)."""

import json
import os
import shutil
import tempfile
import unittest

from retrace_mamr.memory import (
    EpisodicCheckpoint,
    CheckpointBuilder,
    CheckpointBuffer,
    CheckpointStore,
    CheckpointVerifier,
    VerificationResult,
    is_checkpoint_eligible,
)


class TestPhase5Verifier(unittest.TestCase):
    """Covers Tests A through O required for Phase 5."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="retrace_p5_test_")
        self.builder = CheckpointBuilder()
        self.verifier = CheckpointVerifier()
        self.store = CheckpointStore(storage_dir=self.tmp_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_A_valid_checkpoint_passes(self):
        """Test A: Valid checkpoint with deterministic arithmetic passes & is eligible."""
        cp = self.builder.build_checkpoint(
            problem_id="pA",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="12 * 5 = 60\n12 * 10 = 120\n60 + 120 = 180\nFinal Answer: 180",
            meta_output="Multiply 12 by 15.",
            token_count=30,
            token_position=30,
        )
        res = self.verifier.verify_and_attach(cp)
        self.assertEqual(res.verification_status, "PASSED")
        self.assertTrue(res.eligible_for_recovery)
        self.assertTrue(cp.eligible_for_recovery)

    def test_B_missing_required_field_ineligible(self):
        """Test B: Checkpoint missing required fields is FAILED and ineligible."""
        cp = EpisodicCheckpoint(
            checkpoint_id="",
            turn_index=1,
            agent_role="reasoner",
            raw_content="1 + 1 = 2",
            compact_summary="1 + 1 = 2",
            problem_id="",
        )
        res = self.verifier.verify(cp)
        self.assertEqual(res.verification_status, "FAILED")
        self.assertFalse(res.eligible_for_recovery)
        self.assertFalse(self.verifier.is_eligible(cp, res))

    def test_C_invalid_mathematical_expression(self):
        """Test C: Syntax-invalid or division-by-zero math expression is detected as FAILED."""
        cp_syntax = self.builder.build_checkpoint(
            problem_id="pC1",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="5 + * 3 = 8",
            equations=["5 + * 3 = 8"],
        )
        res_syn = self.verifier.verify(cp_syntax)
        self.assertEqual(res_syn.verification_status, "FAILED")
        self.assertFalse(res_syn.eligible_for_recovery)

        cp_div0 = self.builder.build_checkpoint(
            problem_id="pC2",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="10 / 0 = 5",
            equations=["10 / 0 = 5"],
        )
        res_div = self.verifier.verify(cp_div0)
        self.assertEqual(res_div.verification_status, "FAILED")
        self.assertFalse(res_div.eligible_for_recovery)

    def test_D_correct_arithmetic_passes(self):
        """Test D: Correct deterministic calculation passes calculation check."""
        cp = self.builder.build_checkpoint(
            problem_id="pD",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="5040 / 4 = 1260\n\\boxed{1260}",
            equations=["5040 / 4 = 1260"],
            answer_belief="1260",
        )
        res = self.verifier.verify(cp)
        self.assertEqual(res.verification_checks["mathematical"]["status"], "PASSED")
        self.assertEqual(res.verification_checks["deterministic"]["status"], "PASSED")
        self.assertEqual(res.verification_status, "PASSED")

    def test_E_incorrect_arithmetic_fails(self):
        """Test E: Demonstrably incorrect calculation fails and is ineligible."""
        cp = self.builder.build_checkpoint(
            problem_id="pE",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="5040 / 4 = 2520\nFinal Answer: 2520",
            equations=["5040 / 4 = 2520"],
            answer_belief="2520",
        )
        res = self.verifier.verify(cp)
        self.assertEqual(res.verification_checks["mathematical"]["status"], "FAILED")
        self.assertEqual(res.verification_status, "FAILED")
        self.assertFalse(res.eligible_for_recovery)

    def test_F_unsupported_expression_pending(self):
        """Test F: Symbolic/unsupported expression becomes PENDING (not PASSED) and ineligible."""
        cp = self.builder.build_checkpoint(
            problem_id="pF",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="2*x + 5 = 15",
            equations=["2*x + 5 = 15"],
        )
        res = self.verifier.verify(cp)
        self.assertEqual(res.verification_status, "PENDING")
        self.assertFalse(res.eligible_for_recovery)

    def test_G_contradictory_facts_fail(self):
        """Test G: Internal contradiction across facts/equations fails eligibility."""
        cp = self.builder.build_checkpoint(
            problem_id="pG",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="x = 5 and later x = 9. Final Answer: 9",
            equations=["x = 5", "x = 9"],
            answer_belief="9",
        )
        res = self.verifier.verify(cp)
        self.assertEqual(res.verification_checks["internal_consistency"]["status"], "FAILED")
        self.assertEqual(res.verification_status, "FAILED")
        self.assertFalse(res.eligible_for_recovery)

    def test_H_and_I_missing_causal_and_disagreement_signals(self):
        """Tests H & I: Missing causal and disagreement signals are recorded as missing, never fabricated."""
        cp = self.builder.build_checkpoint(
            problem_id="pHI",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="15 * 12 = 180\n#### 180",
            meta_output="",  # Disagreement unavailable
        )
        res = self.verifier.verify(cp)
        self.assertIsNone(cp.causal_influence)
        self.assertIsNone(cp.disagreement)
        self.assertIn("causal_influence", res.missing_signals)
        self.assertIn("agent_disagreement", res.missing_signals)

    def test_J_status_handling_and_confidence_cannot_override(self):
        """Test J: PENDING, NOT_CHECKED, and FAILED are ineligible even with high confidence."""
        cp = self.builder.build_checkpoint("pJ", 1, "reasoner", "2*x = 10", confidence=0.99)
        for status in ("NOT_CHECKED", "PENDING", "FAILED"):
            vr = VerificationResult(
                checkpoint_id=cp.checkpoint_id,
                problem_id=cp.problem_id,
                verification_status=status,
                verification_checks={"structural": {"status": "PASSED", "passed": True}},
                verification_confidence=0.99,
            )
            self.assertFalse(is_checkpoint_eligible(cp, vr))

    def test_K_serialization_round_trip(self):
        """Test K: Verification results survive checkpoint serialization and JSONL reloading."""
        cp = self.builder.build_checkpoint(
            problem_id="pK",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="10 + 20 = 30\n#### 30",
            meta_output="Add 10 and 20.",
        )
        res = self.verifier.verify_and_attach(cp)
        self.store.save_checkpoint(cp)
        self.store.save_verification_audit(res)

        reloaded = self.store.load_checkpoints("pK")
        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded[0].verification_status, "PASSED")
        self.assertTrue(reloaded[0].eligible_for_recovery)
        self.assertIsNotNone(reloaded[0].verification_result)
        self.assertEqual(reloaded[0].verification_result["verification_status"], "PASSED")

    def test_L_buffer_integration_all_k_values(self):
        """Test L: Works with CheckpointBuffer across K=1, 2, 3, and 5."""
        for k in (1, 2, 3, 5):
            buf = CheckpointBuffer(max_size=k, problem_id=f"pL_k{k}")
            for t in range(1, 7):
                cp = self.builder.build_checkpoint(
                    problem_id=f"pL_k{k}",
                    turn_id=t,
                    agent_role="reasoner",
                    reasoner_output=f"{t} * 2 = {t * 2}\n#### {t * 2}",
                )
                self.verifier.verify_and_attach(cp)
                buf.append(cp)
            self.assertEqual(len(buf), k)
            self.assertEqual(len(buf.get_eligible_checkpoints()), k)

    def test_M_problem_isolation(self):
        """Test M: Verification for one problem does not affect another problem."""
        cp1 = self.builder.build_checkpoint("pM1", 1, "reasoner", "2 + 2 = 4\n#### 4")
        cp2 = self.builder.build_checkpoint("pM2", 1, "reasoner", "2 + 2 = 5\n#### 5")
        self.verifier.verify_and_attach(cp1)
        self.verifier.verify_and_attach(cp2)
        self.store.save_checkpoint(cp1)
        self.store.save_checkpoint(cp2)

        l1 = self.store.load_checkpoints("pM1")
        l2 = self.store.load_checkpoints("pM2")
        self.assertEqual(l1[0].verification_status, "PASSED")
        self.assertEqual(l2[0].verification_status, "FAILED")

    def test_N_backward_compatibility_phase4_records(self):
        """Test N: Older Phase 4 JSONL records without Phase 5 fields load safely as NOT_CHECKED."""
        legacy_record = {
            "schema_version": "1.0",
            "checkpoint_id": "pLegacy_t1_reasoner",
            "problem_id": "pLegacy",
            "turn_id": 1,
            "agent_role": "reasoner",
            "summary": "10 + 5 = 15",
            "key_facts": ["10 + 5 = 15"],
            "equations": ["10 + 5 = 15"],
            "answer_belief": "15",
            "verification_status": "NOT_CHECKED",
            "token_count": 10,
            "token_position": 10,
        }
        path = self.store.get_checkpoint_path("pLegacy")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(legacy_record) + "\n")

        loaded = self.store.load_checkpoints("pLegacy")
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].verification_status, "NOT_CHECKED")
        self.assertFalse(loaded[0].eligible_for_recovery)

    def test_O_no_ground_truth_leakage(self):
        """Test O: Verifier ignores benchmark_label and does not use test answers for verification."""
        cp = self.builder.build_checkpoint(
            problem_id="pO",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output="3 + 4 = 7\n#### 7",
        )
        # Even if an adversarial wrong benchmark_label="999" is passed, deterministic check still passes 3+4=7
        res = self.verifier.verify(cp, benchmark_label="999")
        self.assertEqual(res.verification_status, "PASSED")
        self.assertTrue(res.eligible_for_recovery)

    def test_P_latex_units_chained_eqs_and_intermediate_turn(self):
        """Test P: LaTeX units, chained equalities, and intermediate turns verify cleanly."""
        cp = self.builder.build_checkpoint(
            problem_id="pP",
            turn_id=1,
            agent_role="reasoner",
            reasoner_output=(
                r"\[\text{Distance} = 10 \, \text{mph} \times 3 \, \text{hours} = 30 \, \text{miles}\]" "\n"
                r"\[\frac{30 \, \text{miles}}{6 \, \text{mph}} = 5 \, \text{hours}\]"
            ),
            meta_output="Multiply 10 mph by 3 hours, then divide 30 miles by 6 mph.",
        )
        res = self.verifier.verify_and_attach(cp)
        self.assertEqual(res.verification_status, "PASSED")
        self.assertTrue(res.eligible_for_recovery)
        self.assertIsNotNone(cp.disagreement_score)
        self.assertLess(cp.disagreement_score, 0.8)


if __name__ == "__main__":
    unittest.main()
