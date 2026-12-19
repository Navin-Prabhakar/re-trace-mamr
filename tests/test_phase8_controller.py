"""Phase 8 unit and integration tests for the learned recovery controller."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from phase8 import _build_synthetic_smoke_splits, load_training_config
from retrace_mamr.memory.buffer import CheckpointBuffer
from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.recovery.learned_controller import (
    ControllerMLP,
    LearnedRecoveryController,
)
from retrace_mamr.recovery.policy import RecoveryPolicyExecutor
from retrace_mamr.train.controller_dataset import Phase7SplitDatasetLoader
from retrace_mamr.train.controller_preprocessing import ControllerPreprocessor
from retrace_mamr.train.controller_validation import ControllerDatasetValidator
from retrace_mamr.train.label_generation import VALID_LABELS
from retrace_mamr.train.train_controller import Phase8ControllerTrainer
from retrace_mamr.train.trajectory_dataset import FEATURE_SCHEMA


class TestPhase8Controller(unittest.TestCase):
    def test_dataset_loading_and_validation(self) -> None:
        splits = _build_synthetic_smoke_splits()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in splits.items():
                (root / f"{name}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in rows) + "\n",
                    encoding="utf-8",
                )
            loaded, fp = Phase7SplitDatasetLoader().load_splits(root)
            self.assertEqual(len(loaded["train"]), len(splits["train"]))
            self.assertTrue(len(fp) == 16)
            vrep = ControllerDatasetValidator().validate_splits(loaded)
            self.assertTrue(vrep.is_valid_for_training)
            self.assertTrue(vrep.zero_problem_overlap)

    def test_leakage_and_empty_validation_rejected(self) -> None:
        splits = _build_synthetic_smoke_splits()
        # Overlap problem_id across train & validation
        bad_splits = {
            "train": list(splits["train"]),
            "validation": [dict(splits["train"][0])],
            "test": [],
        }
        vrep = ControllerDatasetValidator().validate_splits(bad_splits)
        self.assertFalse(vrep.is_valid_for_training)
        self.assertFalse(vrep.zero_problem_overlap)

        # Empty validation split must be rejected
        empty_val = {"train": splits["train"], "validation": [], "test": []}
        vrep2 = ControllerDatasetValidator().validate_splits(empty_val)
        self.assertFalse(vrep2.is_valid_for_training)

        # Forbidden key in state_features must be rejected
        leaked = {
            "train": [
                {
                    **splits["train"][0],
                    "state_features": {
                        **splits["train"][0]["state_features"],
                        "reference_answer": "42",
                    },
                }
            ],
            "validation": splits["validation"],
            "test": [],
        }
        vrep3 = ControllerDatasetValidator().validate_splits(leaked)
        self.assertFalse(vrep3.is_valid_for_training)
        self.assertIn("reference_answer", vrep3.leakage_keys_detected)

    def test_preprocessing_missing_values_and_feature_order(self) -> None:
        splits = _build_synthetic_smoke_splits()
        train_rows = [dict(r) for r in splits["train"]]
        train_rows[0] = {
            **train_rows[0],
            "state_features": {
                **train_rows[0]["state_features"],
                "disagreement_score": None,
            },
        }
        prep = ControllerPreprocessor(feature_order=list(FEATURE_SCHEMA.keys()))
        prep.fit(train_rows)
        mat = prep.transform(train_rows)
        self.assertEqual(mat.shape[0], len(train_rows))
        self.assertEqual(mat.shape[1], prep.input_dim)
        self.assertFalse(torch.isnan(torch.from_numpy(mat)).any().item())

    def test_mlp_forward_pass(self) -> None:
        model = ControllerMLP(input_dim=20, num_classes=len(VALID_LABELS), hidden_dims=[16, 8])
        x = torch.randn(4, 20)
        out = model(x)
        self.assertEqual(tuple(out.shape), (4, len(VALID_LABELS)))

    def test_training_checkpoint_reload_and_reproducibility(self) -> None:
        splits = _build_synthetic_smoke_splits()
        cfg = load_training_config("configs/controller_training.yaml")
        cfg["training"]["max_epochs"] = 12

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            res1 = Phase8ControllerTrainer(cfg).train(
                splits=splits, dataset_fingerprint="fp1", checkpoint_dir=tmp1
            )
            res2 = Phase8ControllerTrainer(cfg).train(
                splits=splits, dataset_fingerprint="fp1", checkpoint_dir=tmp2
            )
            self.assertEqual(res1["status"], "success")
            self.assertEqual(
                res1["best_validation_metrics"]["accuracy"],
                res2["best_validation_metrics"]["accuracy"],
            )
            self.assertTrue((Path(tmp1) / "model.pt").exists())
            self.assertTrue((Path(tmp1) / "controller_metadata.json").exists())
            self.assertTrue((Path(tmp1) / "training_history.json").exists())
            self.assertTrue((Path(tmp1) / "validation_metrics.json").exists())

            reloaded = LearnedRecoveryController.load_checkpoint(tmp1)
            sample_feats = splits["validation"][0]["state_features"]
            pred = reloaded.predict(sample_feats)
            self.assertIn(pred["action"], VALID_LABELS)
            self.assertAlmostEqual(sum(pred["probabilities"].values()), 1.0, places=4)

    def test_phase6_integration_and_invalid_rollback_safety(self) -> None:
        splits = _build_synthetic_smoke_splits()
        cfg = load_training_config("configs/controller_training.yaml")
        cfg["training"]["max_epochs"] = 5

        with tempfile.TemporaryDirectory() as tmp:
            Phase8ControllerTrainer(cfg).train(
                splits=splits, dataset_fingerprint="fp1", checkpoint_dir=tmp
            )
            controller = LearnedRecoveryController.load_checkpoint(tmp)
            executor = RecoveryPolicyExecutor(max_window_k=3, log_dir=tmp)

            # Force prediction to ROLLBACK_1 by mocking predict() output
            controller.predict = lambda _: {
                "action": "ROLLBACK_1",
                "raw_prediction": "ROLLBACK_1",
                "scores": {a: 0.0 for a in VALID_LABELS},
                "probabilities": {a: (1.0 if a == "ROLLBACK_1" else 0.0) for a in VALID_LABELS},
                "confidence": 0.99,
            }

            # Case 1: Checkpoint is FAILED -> must reject ROLLBACK_1 and fallback to CONTINUE
            buf = CheckpointBuffer(max_size=3)
            cp_bad = EpisodicCheckpoint(
                checkpoint_id="p1_t1",
                problem_id="p1",
                turn_index=1,
                agent_role="reasoner",
                raw_content="bad step",
                compact_summary="bad step",
                verification_status="FAILED",
                eligible_for_recovery=False,
            )
            buf.append(cp_bad)
            state_bad = {
                "problem": {"id": "p1", "question": "2+2?"},
                "problem_id": "p1",
                "buffer": buf,
                "current_turn": 2,
                "consecutive_revisions": 0,
                "restart_count": 0,
            }
            decision, audit = controller.select_recovery_decision(
                splits["validation"][0]["state_features"], state_bad, executor
            )
            self.assertEqual(audit["raw_predicted_action"], "ROLLBACK_1")
            self.assertTrue(audit["fallback_applied"])
            self.assertEqual(decision.action, "CONTINUE")

            # Case 2: Checkpoint is PASSED & eligible -> ROLLBACK_1 is allowed and executed
            buf_ok = CheckpointBuffer(max_size=3, problem_id="p1")
            cp_ok = EpisodicCheckpoint(
                checkpoint_id="p1_t1",
                problem_id="p1",
                turn_index=1,
                agent_role="reasoner",
                raw_content="good step",
                compact_summary="good step",
                verification_status="PASSED",
                eligible_for_recovery=True,
            )
            buf_ok.append(cp_ok)
            state_ok = {**state_bad, "buffer": buf_ok}
            decision_ok, audit_ok = controller.select_recovery_decision(
                splits["validation"][0]["state_features"], state_ok, executor
            )
            self.assertFalse(audit_ok["fallback_applied"])
            self.assertEqual(decision_ok.action, "ROLLBACK_1")
            exec_res = executor.execute_action(decision_ok, state_ok)
            self.assertEqual(exec_res["execution_status"], "succeeded")

    def test_state_to_features_online_offline_parity(self) -> None:
        from retrace_mamr.recovery.features import CONTROLLER_FEATURE_ORDER, state_to_features
        from retrace_mamr.train.trajectory_dataset import ControllerFeatureSchemaExtractor as OfflineExtractor

        steps = [
            {"turn_id": 1, "extracted_answer": "40", "checkpoint_id": "c1", "checkpoint_verification_status": "PASSED"},
            {
                "turn_id": 2,
                "extracted_answer": "80",
                "checkpoint_id": "c2",
                "checkpoint_verification_status": "PASSED",
                "checkpoint_eligibility": True,
                "tokens_before_action": 512,
                "discarded_token_count": 128,
                "revision_count": 1,
                "restart_count": 0,
                "features": {
                    "disagreement_score": 0.25,
                    "causal_influence": 0.4,
                    "checkpoint_confidence": 0.9,
                    "latest_checkpoint_age": 1,
                },
            },
        ]
        offline_feats, _ = OfflineExtractor().extract(steps[1], steps, max_turns=4, eligible_depths=[1])
        online_feats = state_to_features(
            turn_index=2,
            max_turns=4,
            disagreement_score=0.25,
            causal_influence=0.4,
            checkpoint_verification_status="PASSED",
            checkpoint_eligibility=True,
            checkpoint_confidence=0.9,
            eligible_depths=[1],
            latest_checkpoint_age=1,
            recent_answers=["40", "80"],
            recent_error_flag=False,
            revision_count=1,
            restart_count=0,
            has_valid_answer=True,
            token_usage_before_action=512,
            checkpoint_token_savings_estimate=128,
        )
        self.assertEqual(tuple(online_feats.keys()), CONTROLLER_FEATURE_ORDER)
        self.assertEqual(offline_feats, online_feats)


if __name__ == "__main__":
    unittest.main()
