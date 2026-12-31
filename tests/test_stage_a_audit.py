"""Stage A Launch-Blocking Audit Tests & Matched Controls Verification (Page 26)."""

import json
import tempfile
import unittest
from pathlib import Path

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline
from retrace_mamr.eval.audit_schema import (
    build_manifest,
    rebuild_summary_from_saved_rows,
    validate_run_directory,
    write_auditable_run_dir,
)
from retrace_mamr.memory import CheckpointBuffer, CheckpointBuilder, CheckpointVerifier, SelectiveReplayEngine
from retrace_mamr.recovery.heuristic import HeuristicRecoveryController


class TestStageAAudit(unittest.TestCase):
    """Covers the 4 launch-blocking tests from Page 26 and M0-M4b matched controls."""

    def test_1_gold_label_isolation(self) -> None:
        """Changing gold label with fixed question must not alter turns, actions, or extracted answer."""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            c1 = LLMClient(backend="mock")
            c1.register_mock_response("Execute your reasoning step:", "Step 1: 6 * 7 = 42\n#### 42")
            c1.register_mock_response("Execute your reasoning step:", "Step 2: Verified 42\n#### 42")
            p1 = TwoAgentPipeline(client=c1, enable_memory=True, enable_verification=True, memory_k=3)
            r1 = p1.solve_problem_with_recovery(
                question="What is 6 * 7?",
                question_id="q_iso",
                reference_answer="42",
                final_answer="42",
                max_turns=2,
                baseline_mode="heuristic",
                log_dir=tmp1,
            )

            c2 = LLMClient(backend="mock")
            c2.register_mock_response("Execute your reasoning step:", "Step 1: 6 * 7 = 42\n#### 42")
            c2.register_mock_response("Execute your reasoning step:", "Step 2: Verified 42\n#### 42")
            p2 = TwoAgentPipeline(client=c2, enable_memory=True, enable_verification=True, memory_k=3)
            r2 = p2.solve_problem_with_recovery(
                question="What is 6 * 7?",
                question_id="q_iso",
                reference_answer="999",
                final_answer="999",
                max_turns=2,
                baseline_mode="heuristic",
                log_dir=tmp2,
            )

            self.assertEqual(r1["extracted_answer"], r2["extracted_answer"])
            self.assertEqual(
                [(h["turn"], h["action"], h["extracted_answer"]) for h in r1["turn_history"]],
                [(h["turn"], h["action"], h["extracted_answer"]) for h in r2["turn_history"]],
            )
            self.assertTrue(r1["is_correct"])
            self.assertFalse(r2["is_correct"])

    def test_2_deterministic_replay_and_invariants(self) -> None:
        """Replaying a fixed state twice yields identical target, context digest, and rejects invalid states."""
        builder = CheckpointBuilder()
        verifier = CheckpointVerifier()
        replay = SelectiveReplayEngine()

        def _run_once():
            buf = CheckpointBuffer(max_size=3, problem_id="q_rep")
            cp1 = builder.build_checkpoint("q_rep", 1, "reasoner", "Step 1: 2+2=4\n#### 4", "Plan 1", token_count=50)
            verifier.verify_and_attach(cp1)
            buf.append(cp1)
            cp2 = builder.build_checkpoint("q_rep", 2, "reasoner", "Step 2: 4+1=5\n#### 5", "Plan 2", token_count=40)
            verifier.verify_and_attach(cp2)
            buf.append(cp2)
            return replay.execute_rollback("2+2+1?", "q_rep", buf, rollback_depth=2, latest_meta_directive="Retry from step 1")

        res_a = _run_once()
        res_b = _run_once()
        self.assertTrue(res_a.success)
        self.assertEqual(res_a.checkpoint_id, res_b.checkpoint_id)
        self.assertEqual(res_a.reconstructed_context, res_b.reconstructed_context)
        self.assertEqual(res_a.discarded_checkpoint_ids, res_b.discarded_checkpoint_ids)

        # Reject cross-problem ID and infeasible depth
        bad_buf = CheckpointBuffer(max_size=3, problem_id="other_q")
        res_cross = replay.execute_rollback("Q", "q_rep", bad_buf, rollback_depth=1, latest_meta_directive="Retry")
        self.assertFalse(res_cross.success)
        res_depth = replay.execute_rollback("Q", "q_rep", CheckpointBuffer(max_size=3, problem_id="q_rep"), 5, "Retry")
        self.assertFalse(res_depth.success)

    def test_3_empty_output_after_reset_does_not_leak_stale_answer(self) -> None:
        """Empty output after FULL_RESTART must leave extracted_answer=None, never a stale candidate."""
        with tempfile.TemporaryDirectory() as tmp:
            client = LLMClient(backend="mock")
            # Turn 1 produces answer 42; Turn 1 triggers restart? Use full_restart mode:
            # Turn 1 produces 42 -> FULL_RESTART clears final_extracted_answer; Turn 2 produces empty/no answer
            client.register_mock_response("Execute your reasoning step:", "Attempt 1: #### 42")
            client.register_mock_response("Execute your reasoning step:", "I cannot determine any number.")
            pipeline = TwoAgentPipeline(client=client, enable_memory=True, enable_verification=True, memory_k=3)
            res = pipeline.solve_problem_with_recovery(
                question="What is 6 * 7?",
                question_id="q_stale",
                reference_answer="42",
                final_answer="42",
                max_turns=2,
                baseline_mode="full_restart",
                log_dir=tmp,
            )
            self.assertIsNone(res["extracted_answer"])
            self.assertFalse(res["is_correct"])

    def test_4_auditable_run_directory_and_rebuild_invariants(self) -> None:
        """Verifies Stage A schema write/validate and failure on cap exceedance or duplicate keys."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_001"
            manifest = build_manifest(
                dataset_source="math500",
                revision="v1",
                split="test",
                items=[{"id": "q1"}],
                seed_derivation={"seed": 42},
                model_id="Qwen/Qwen2.5-3B-Instruct",
                tokenizer_id="Qwen/Qwen2.5-3B-Instruct",
                actual_backend="mock",
                prompt_hashes={"meta": "abc", "reasoner": "def"},
                generation_settings={"token_budget": 1024, "temperature": 0.7},
                device="cpu",
                config={"k": 3},
            )
            turns = [{"episode_id": "ep1", "turn_id": 1, "tokens_generated": 200, "revision": "v1"}]
            decisions = [{"episode_id": "ep1", "turn_id": 1, "chosen_action": "FINISH", "executed_action": "FINISH", "eligible_checkpoint_ids": []}]
            grades = [{"episode_id": "ep1", "question_id": "q1", "initial_correctness": True, "final_correctness": True, "timeout": False}]

            write_auditable_run_dir(run_dir, manifest=manifest, turns=turns, decisions=decisions, grades=grades)
            ok, errs = validate_run_directory(run_dir)
            self.assertTrue(ok, msg=f"Unexpected validation errors: {errs}")

            # Violating token cap must fail rebuild
            bad_turns = [{"episode_id": "ep1", "turn_id": 1, "tokens_generated": 2048, "revision": "v1"}]
            (run_dir / "turns.jsonl").write_text(json.dumps(bad_turns[0]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rebuild_summary_from_saved_rows(run_dir)

    def test_matched_controls_m0_m1_m3_m4_m4b(self) -> None:
        """Verifies M0 Direct, M1 Stop, M3 Revise, M4 Matched reset, and M4b Tuned restart."""
        buf = CheckpointBuffer(max_size=3, problem_id="q_ctrl")
        cp = CheckpointBuilder().build_checkpoint("q_ctrl", 1, "reasoner", "2+2=4\n#### 4", "Plan", token_count=30)
        CheckpointVerifier().verify_and_attach(cp)
        buf.append(cp)

        base_state = {
            "buffer": buf,
            "current_turn": 2,
            "max_turns": 4,
            "current_token_count": 100,
            "token_budget": 4096,
            "consecutive_revisions": 0,
            "restart_count": 0,
            "recovery_action_count": 0,
            "verification_result": {"verification_status": "FAILED", "eligible_for_recovery": False},
            "current_output": {"output": "wrong", "extracted_answer": "5", "is_restart": False},
        }

        m0 = HeuristicRecoveryController(baseline_mode="m0_direct").choose_action(base_state)
        self.assertEqual(m0.action, "FINISH")

        m1 = HeuristicRecoveryController(baseline_mode="m1_stop").choose_action(base_state)
        self.assertEqual(m1.action, "FINISH")

        m3 = HeuristicRecoveryController(baseline_mode="m3_revise").choose_action(base_state)
        self.assertEqual(m3.action, "REVISE_LAST")

        m4 = HeuristicRecoveryController(baseline_mode="m4_matched_reset").choose_action(base_state)
        self.assertEqual(m4.action, "FULL_RESTART")

        m4b = HeuristicRecoveryController(baseline_mode="m4b_tuned_restart").choose_action(base_state)
        self.assertEqual(m4b.action, "FULL_RESTART")

    def test_stage_b_branch_pilot_smoke(self) -> None:
        """Verifies Stage B counterfactual branch pilot emits manifest, branches.jsonl, and summary."""
        from scripts.run_branch_pilot import run_branch_pilot

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_branch_pilot(
                dataset="data/gsm8k_sample.jsonl",
                num_questions=2,
                repeats=2,
                backend="mock",
                output_dir=tmp,
            )
            self.assertEqual(summary["num_questions"], 2)
            self.assertIn("STOP", summary["actions"])
            self.assertTrue((Path(tmp) / "manifest.json").exists())
            self.assertTrue((Path(tmp) / "branches.jsonl").exists())
            self.assertTrue((Path(tmp) / "branch_summary.json").exists())

    def test_prepare_clean_splits_deduplication(self) -> None:
        """Verifies test-overlap and internal-duplicate removal across dev/train/test splits."""
        from scripts.prepare_clean_splits import build_clean_splits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_path = root / "test.jsonl"
            cand_path = root / "candidates.jsonl"

            test_path.write_text(
                json.dumps({"id": "t1", "question": "What is 2 + 2?", "final_answer": "4"}) + "\n",
                encoding="utf-8",
            )
            candidates = [
                {"id": "c_leak", "question": "what is  2 + 2 ?", "final_answer": "4"},
                {"id": "c1", "question": "What is 3 + 3?", "final_answer": "6"},
                {"id": "c1_dup", "question": "What is 3 + 3?", "final_answer": "6"},
                {"id": "c2", "question": "What is 4 + 4?", "final_answer": "8"},
                {"id": "c3", "question": "What is 5 + 5?", "final_answer": "10"},
            ]
            cand_path.write_text("\n".join(json.dumps(c) for c in candidates) + "\n", encoding="utf-8")

            manifest = build_clean_splits(
                output_dir=str(root / "out"),
                test_files=[str(test_path)],
                train_files=[str(cand_path)],
                dev_size=2,
                train_size=2,
                seed=42,
            )
            self.assertEqual(manifest["excluded_test_overlap"], 1)
            self.assertEqual(manifest["excluded_internal_duplicates"], 1)
            self.assertEqual(manifest["dev_count"], 2)
            self.assertEqual(manifest["train_count"], 1)

    def test_stage_c_value_controller_trainer(self) -> None:
        """Verifies Stage C masked action-value trainer fits and saves checkpoint + sweep."""
        from scripts.run_branch_pilot import run_branch_pilot
        from scripts.train_action_value_controller import train_and_select_value_controller

        with tempfile.TemporaryDirectory() as tmp:
            branch_dir = Path(tmp) / "branches"
            ckpt_dir = Path(tmp) / "ckpt"
            run_branch_pilot(
                dataset="data/gsm8k_sample.jsonl",
                num_questions=4,
                repeats=2,
                backend="mock",
                output_dir=str(branch_dir),
            )
            res = train_and_select_value_controller(
                branches_path=str(branch_dir / "branches.jsonl"),
                output_dir=str(ckpt_dir),
                lambdas=(0.0, 0.10),
                taus=(0.0, 0.02),
                epochs=5,
            )
            self.assertIn("best_config", res)
            self.assertTrue((ckpt_dir / "value_controller.pt").exists())
            self.assertTrue((ckpt_dir / "value_controller_metadata.json").exists())

    def test_stage_d_clean_room_table_rebuilder(self) -> None:
        """Verifies clean-room T2/T3 rebuild with paired bootstrap CI and McNemar p-value."""
        from scripts.rebuild_paper_tables import rebuild_tables

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, acc_flags in (("m4b_restart", [True, False, True]), ("m7_retrace", [True, True, True])):
                rdir = root / name
                manifest = build_manifest(
                    dataset_source="math500",
                    revision="v1",
                    split="test",
                    items=[{"id": f"q{i}"} for i in range(3)],
                    seed_derivation={"seed": 42},
                    model_id="Qwen/Qwen2.5-3B-Instruct",
                    tokenizer_id="Qwen/Qwen2.5-3B-Instruct",
                    actual_backend="mock",
                    prompt_hashes={"meta": "a", "reasoner": "b"},
                    generation_settings={"token_budget": 4096},
                    device="cpu",
                    config={"method": name},
                )
                turns = [
                    {"episode_id": f"ep{i}", "turn_id": 1, "tokens_generated": 100, "time_per_call": 1.2, "revision": "v1"}
                    for i in range(3)
                ]
                decisions = [
                    {"episode_id": f"ep{i}", "turn_id": 1, "chosen_action": "FINISH", "executed_action": "FINISH", "eligible_checkpoint_ids": []}
                    for i in range(3)
                ]
                grades = [
                    {"episode_id": f"ep{i}", "question_id": f"q{i}", "initial_correctness": acc_flags[i], "final_correctness": acc_flags[i], "timeout": False}
                    for i in range(3)
                ]
                write_auditable_run_dir(rdir, manifest=manifest, turns=turns, decisions=decisions, grades=grades)

            out_tables = root / "tables"
            res = rebuild_tables(
                run_dirs=[str(root / "m4b_restart"), str(root / "m7_retrace")],
                comparator_name="m4b_restart",
                output_dir=str(out_tables),
                n_resamples=500,
            )
            self.assertEqual(len(res["t2"]), 2)
            self.assertTrue((out_tables / "T2_main_comparison.csv").exists())
            self.assertTrue((out_tables / "T3_mechanism_cost.csv").exists())

    def test_stage_d_eval_runner_smoke(self) -> None:
        """Verifies Stage D eval runner writes a valid Stage A auditable run directory."""
        from scripts.run_stage_d_eval import run_stage_d_eval

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "m1_stop_s42"
            summary = run_stage_d_eval(
                dataset="data/gsm8k_sample.jsonl",
                method="m1_stop",
                seed=42,
                start_idx=0,
                end_idx=2,
                backend="mock",
                output_dir=str(rdir),
            )
            self.assertEqual(summary["trials"], 2)
            ok, errs = validate_run_directory(rdir)
            self.assertTrue(ok, msg=f"Stage D output failed audit validation: {errs}")

    def test_m7_retrace_end_to_end(self) -> None:
        """Verifies Stage B/C 20-feature training -> Stage D M7 ReTrace serving & audit."""
        from scripts.run_branch_pilot import run_branch_pilot
        from scripts.run_stage_d_eval import run_stage_d_eval
        from scripts.train_action_value_controller import train_and_select_value_controller

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "branches"
            cdir = Path(tmp) / "ckpt"
            ddir = Path(tmp) / "m7_run"
            run_branch_pilot(
                dataset="data/gsm8k_sample.jsonl",
                num_questions=4,
                repeats=2,
                backend="mock",
                output_dir=str(bdir),
            )
            train_and_select_value_controller(
                branches_path=str(bdir / "branches.jsonl"),
                output_dir=str(cdir),
                lambdas=(0.0, 0.10),
                taus=(0.0, 0.02),
                epochs=5,
            )
            summary = run_stage_d_eval(
                dataset="data/gsm8k_sample.jsonl",
                method="m7_retrace",
                seed=42,
                start_idx=0,
                end_idx=2,
                backend="mock",
                output_dir=str(ddir),
                controller_dir=str(cdir),
            )
            self.assertEqual(summary["trials"], 2)
            ok, errs = validate_run_directory(ddir)
            self.assertTrue(ok, msg=f"M7 ReTrace output failed audit validation: {errs}")

    def test_parity6_controller_invariant_to_shifted_fields(self) -> None:
        from scripts.run_branch_pilot import run_branch_pilot
        from scripts.train_action_value_controller import train_and_select_value_controller
        from retrace_mamr.recovery.value_controller import ActionValueController, encode_state_action

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "branches"
            cdir = Path(tmp) / "ctrl_p6"
            run_branch_pilot(
                dataset="data/gsm8k_sample.jsonl",
                num_questions=4,
                repeats=1,
                backend="mock",
                output_dir=str(bdir),
            )
            meta = train_and_select_value_controller(
                branches_path=str(bdir / "branches.jsonl"),
                output_dir=str(cdir),
                lambdas=(0.0, 0.10),
                taus=(0.0, 0.02),
                epochs=5,
                feature_subset_name="parity6",
            )
            self.assertEqual(meta["feature_subset_name"], "parity6")
            self.assertEqual(len(meta["feature_subset"]), 6)

            ctrl = ActionValueController.load(cdir)
            base_sf = {
                "turn_index": 1,
                "max_turns": 4,
                "remaining_turns": 3,
                "disagreement_score": 0.15,
                "causal_influence": None,
                "checkpoint_verification_status": "PASSED",
                "checkpoint_eligibility": True,
                "checkpoint_confidence": None,
                "eligible_checkpoint_count": 1,
                "eligible_depths_mask_1": 1,
                "eligible_depths_mask_2": 0,
                "eligible_depths_mask_3": 0,
                "latest_checkpoint_age": 0,
                "answer_stability": None,
                "recent_error_flag": False,
                "revision_count": 0,
                "restart_count": 0,
                "has_valid_answer": 1.0,
                "token_usage_before_action": 1024,
                "checkpoint_token_savings_estimate": 0,
            }
            online_sf = dict(base_sf)
            online_sf["causal_influence"] = 0.85
            online_sf["checkpoint_confidence"] = 0.90
            online_sf["eligible_checkpoint_count"] = 0
            online_sf["eligible_depths_mask_1"] = 0
            online_sf["latest_checkpoint_age"] = None
            online_sf["answer_stability"] = 1.0

            v_off = encode_state_action({"state_features": base_sf}, "CONTINUE", feature_subset=ctrl.feature_subset)
            v_on = encode_state_action({"state_features": online_sf}, "CONTINUE", feature_subset=ctrl.feature_subset)
            self.assertEqual(v_off, v_on)

    def test_budget_aware_retrace_gate(self) -> None:
        from retrace_mamr.memory.buffer import CheckpointBuffer
        from retrace_mamr.recovery.heuristic import HeuristicRecoveryController

        ctrl = HeuristicRecoveryController(baseline_mode="budget_aware_retrace")
        buf = CheckpointBuffer(max_size=3, problem_id="q1")

        # Ample headroom (GSM8K-like: 500 tok/turn, remaining 3596 >= 1000) -> allows reset
        st_roomy = {
            "buffer": buf,
            "current_turn": 1,
            "max_turns": 4,
            "current_token_count": 500,
            "token_budget": 4096,
            "verification_result": {"verification_status": "FAILED", "eligible_for_recovery": False},
            "current_output": {"extracted_answer": "42", "is_restart": True, "verification_status": "FAILED"},
        }
        d_roomy = ctrl.choose_action(st_roomy)
        self.assertEqual(d_roomy.action, "FULL_RESTART")

        # Tight headroom (MATH-500-like: 2200 tok after 2 turns, remaining 1896 < 2200) -> FINISH with answer
        st_tight_ans = dict(st_roomy, current_turn=2, current_token_count=2200)
        d_tight_ans = ctrl.choose_action(st_tight_ans)
        self.assertEqual(d_tight_ans.action, "FINISH")
        self.assertIn("budget_gate_suppressed_", d_tight_ans.reason)

        # Tight headroom WITHOUT answer -> CONTINUE non-destructively
        st_tight_noans = dict(
            st_tight_ans,
            current_output={"extracted_answer": None, "is_restart": True, "verification_status": "FAILED"},
        )
        d_tight_noans = ctrl.choose_action(st_tight_noans)
        self.assertEqual(d_tight_noans.action, "CONTINUE")


if __name__ == "__main__":
    unittest.main()
