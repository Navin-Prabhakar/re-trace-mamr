"""Phase 7 unit and integration tests for controller data collection (Tests A-I)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from phase7 import run_collection
from retrace_mamr.train.data_statistics import DatasetStatisticsReporter
from retrace_mamr.train.dataset_split import ProblemGroupedSplitter
from retrace_mamr.train.label_generation import RetrospectiveLabelGenerator
from retrace_mamr.train.label_validation import (
    FORBIDDEN_LEAKAGE_KEYS,
    LabelQualityValidator,
)
from retrace_mamr.train.trajectory_dataset import (
    ControllerDatasetBuilder,
    ControllerFeatureSchemaExtractor,
    FEATURE_SCHEMA,
    Phase6LogIngestor,
    TrajectoryValidator,
)


def _sample_phase6_eval_payload() -> dict:
    return {
        "timestamp": "2026-12-03T01:05:29Z",
        "baseline_mode": "heuristic",
        "k": 3,
        "results": [
            {
                "id": "p1",
                "is_correct": True,
                "turns_executed": 2,
                "total_tokens": 300,
                "discarded_tokens": 0,
                "recovery_action_count": 2,
                "restart_count": 0,
                "recovery_events": [
                    {
                        "problem_id": "p1",
                        "trajectory_id": "t_p1",
                        "turn_id": 1,
                        "action": "CONTINUE",
                        "rollback_depth": None,
                        "checkpoint_id": "p1_t1",
                        "checkpoint_verification_status": "PASSED",
                        "checkpoint_eligibility": True,
                        "features": {
                            "disagreement_score": 0.1,
                            "causal_influence": 0.8,
                            "checkpoint_confidence": 0.9,
                        },
                        "decision_reason": "verified",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "42",
                        "tokens_before_action": 120,
                    },
                    {
                        "problem_id": "p1",
                        "trajectory_id": "t_p1",
                        "turn_id": 2,
                        "action": "FINISH",
                        "rollback_depth": None,
                        "checkpoint_id": "p1_t2",
                        "checkpoint_verification_status": "PASSED",
                        "checkpoint_eligibility": True,
                        "features": {
                            "disagreement_score": 0.0,
                            "causal_influence": 0.9,
                            "checkpoint_confidence": 0.95,
                        },
                        "decision_reason": "converged",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "42",
                        "tokens_before_action": 300,
                    },
                ],
            },
            {
                "id": "p2",
                "is_correct": False,
                "turns_executed": 2,
                "total_tokens": 410,
                "discarded_tokens": 140,
                "recovery_action_count": 2,
                "restart_count": 0,
                "recovery_events": [
                    {
                        "problem_id": "p2",
                        "trajectory_id": "t_p2",
                        "turn_id": 1,
                        "action": "CONTINUE",
                        "rollback_depth": None,
                        "checkpoint_id": "p2_t1",
                        "checkpoint_verification_status": "PASSED",
                        "checkpoint_eligibility": True,
                        "features": {
                            "disagreement_score": 0.2,
                            "causal_influence": None,
                            "checkpoint_confidence": 0.85,
                        },
                        "decision_reason": "initial",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "5",
                        "tokens_before_action": 140,
                    },
                    {
                        "problem_id": "p2",
                        "trajectory_id": "t_p2",
                        "turn_id": 2,
                        "action": "CONTINUE",
                        "rollback_depth": None,
                        "checkpoint_id": "p2_t2",
                        "checkpoint_verification_status": "FAILED",
                        "checkpoint_eligibility": False,
                        "features": {
                            "disagreement_score": 0.85,
                            "causal_influence": 0.2,
                            "checkpoint_confidence": 0.2,
                        },
                        "decision_reason": "continued despite error",
                        "execution_status": "EXECUTED",
                        "extracted_answer": "6",
                        "tokens_before_action": 410,
                    },
                ],
            },
        ],
    }


class TestPhase7DataCollection(unittest.TestCase):
    def test_A_raw_ingestion_dedup_and_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "phase6_eval.json").write_text(
                json.dumps(_sample_phase6_eval_payload()), encoding="utf-8"
            )
            # Duplicate event + malformed line + new trajectory event
            dup_event = _sample_phase6_eval_payload()["results"][0]["recovery_events"][0]
            new_event = {
                "problem_id": "p3",
                "trajectory_id": "t_p3",
                "turn_id": 1,
                "action": "FULL_RESTART",
                "checkpoint_verification_status": "FAILED",
                "execution_status": "EXECUTED",
                "is_final_correct": False,
            }
            (root / "recovery_events.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(dup_event),
                        "{broken_json",
                        json.dumps(new_event),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            ingestor = Phase6LogIngestor()
            trajs, report = ingestor.ingest_directory(root)
            self.assertEqual(len(trajs), 3)
            self.assertEqual(report.malformed_lines, 1)
            self.assertEqual(report.duplicate_events, 1)

            missing_trajs, missing_rep = ingestor.ingest_directory(root / "missing")
            self.assertEqual(missing_trajs, [])
            self.assertTrue(missing_rep.warnings)

    def test_B_trajectory_validation(self) -> None:
        validator = TrajectoryValidator()
        valid_traj = {
            "trajectory_id": "t1",
            "problem_id": "p1",
            "is_final_correct": True,
            "steps": [{"turn_id": 1, "action": "CONTINUE", "execution_status": "EXECUTED"}],
        }
        partial_traj = {
            "trajectory_id": "t2",
            "problem_id": "p2",
            "is_final_correct": None,
            "steps": [{"turn_id": 1, "action": "CONTINUE", "execution_status": "EXECUTED"}],
        }
        invalid_traj = {"trajectory_id": "", "problem_id": "p3", "steps": []}

        self.assertEqual(validator.validate(valid_traj)[0], "VALID")
        self.assertEqual(validator.validate(partial_traj)[0], "PARTIALLY_VALID")
        self.assertEqual(validator.validate(invalid_traj)[0], "INVALID")

    def test_C_feature_schema_and_zero_leakage(self) -> None:
        extractor = ControllerFeatureSchemaExtractor()
        step = {
            "turn_id": 2,
            "action": "CONTINUE",
            "checkpoint_id": "c2",
            "checkpoint_verification_status": "PASSED",
            "checkpoint_eligibility": True,
            "features": {
                "disagreement_score": 0.4,
                "is_final_correct": True,
                "reference_answer": "42",
                "retrospective_label": "CONTINUE",
            },
            "extracted_answer": "42",
        }
        feats, missing = extractor.extract(step, [step], max_turns=6, eligible_depths=[1])
        self.assertEqual(set(feats.keys()), set(FEATURE_SCHEMA.keys()))
        for forbidden in FORBIDDEN_LEAKAGE_KEYS:
            self.assertNotIn(forbidden, feats)
        self.assertIn("causal_influence", missing)
        self.assertIsNone(feats["causal_influence"])

    def test_D_retrospective_labels_and_ambiguity(self) -> None:
        gen = RetrospectiveLabelGenerator(max_window_k=3)
        res_unknown = gen.generate_label(
            step_record={"turn_id": 1, "action": "CONTINUE"},
            trajectory_steps=[{"turn_id": 1, "action": "CONTINUE"}],
            is_final_correct=None,
            eligible_depths=[],
        )
        self.assertEqual(res_unknown.label_confidence, "UNLABELED")
        self.assertEqual(res_unknown.retrospective_label, "UNLABELED")

        res_rollback = gen.generate_label(
            step_record={
                "turn_id": 2,
                "action": "CONTINUE",
                "checkpoint_verification_status": "FAILED",
            },
            trajectory_steps=[
                {"turn_id": 1, "action": "CONTINUE"},
                {"turn_id": 2, "action": "CONTINUE"},
            ],
            is_final_correct=False,
            eligible_depths=[1],
        )
        self.assertEqual(res_rollback.retrospective_label, "ROLLBACK_1")

    def test_E_label_quality_validator(self) -> None:
        val = LabelQualityValidator(max_window_k=3)
        bad_row = {
            "retrospective_label": "ROLLBACK_2",
            "label_confidence": "HIGH_CONFIDENCE",
            "label_reason": "test",
            "label_source": "unit_test",
            "available_rollback_depths": [1],
            "eligible_checkpoint_ids": ["c1"],
            "state_features": {"reference_answer": "42"},
        }
        ok, reasons = val.validate_example(bad_row)
        self.assertFalse(ok)
        self.assertTrue(
            any("rollback_target_unavailable_or_ineligible" in r for r in reasons)
        )
        self.assertTrue(
            any("future_or_ground_truth_leakage_in_features" in r for r in reasons)
        )

    def test_F_dataset_builder_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "phase6_eval.json").write_text(
                json.dumps(_sample_phase6_eval_payload()), encoding="utf-8"
            )
            trajs, _ = Phase6LogIngestor().ingest_directory(root)
            out_dir = root / "out"
            artifacts = ControllerDatasetBuilder(max_window_k=3, max_turns=6).build_dataset(
                trajs, output_dir=out_dir, export_parquet=True
            )
            self.assertTrue(Path(artifacts.jsonl_path).exists())
            self.assertTrue(Path(artifacts.ambiguous_path).exists())
            self.assertTrue(Path(artifacts.rejected_path).exists())
            self.assertEqual(len(artifacts.valid_examples), 2)
            self.assertEqual(len(artifacts.ambiguous_examples), 2)

    def test_G_problem_grouped_splitter_zero_overlap(self) -> None:
        examples = [
            {"problem_id": f"p{i}", "trajectory_id": f"t{i}", "turn_id": 1}
            for i in range(10)
            for _ in range(2)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            res = ProblemGroupedSplitter().split(
                examples, 0.7, 0.15, 0.15, seed=42, output_dir=tmp
            )
            self.assertTrue(res.zero_problem_overlap)
            self.assertTrue(res.zero_trajectory_overlap)
            self.assertEqual(sum(res.example_counts.values()), len(examples))
            for name in ("train", "validation", "test"):
                self.assertTrue(Path(res.saved_paths[name]).exists())

        with self.assertRaises(ValueError):
            ProblemGroupedSplitter().split(examples, 0.5, 0.5, 0.5)

    def test_H_statistics_reporter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "phase6_eval.json").write_text(
                json.dumps(_sample_phase6_eval_payload()), encoding="utf-8"
            )
            trajs, ing_rep = Phase6LogIngestor().ingest_directory(root)
            artifacts = ControllerDatasetBuilder().build_dataset(
                trajs, output_dir=root / "out", export_parquet=False
            )
            split_res = ProblemGroupedSplitter().split(artifacts.valid_examples)
            report = DatasetStatisticsReporter().build_report(
                ing_rep, artifacts, split_res
            )
            self.assertTrue(report["leakage_check"]["passed"])
            self.assertEqual(report["ingestion"]["total_trajectories"], 2)

    def test_I_end_to_end_collection_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "in"
            in_dir.mkdir()
            (in_dir / "phase6_eval.json").write_text(
                json.dumps(_sample_phase6_eval_payload()), encoding="utf-8"
            )
            out_dir = root / "dataset"
            report = run_collection(
                input_log_dir=in_dir,
                output_dir=out_dir,
                export_parquet=False,
            )
            self.assertTrue((out_dir / "controller_dataset.jsonl").exists())
            self.assertTrue((out_dir / "dataset_statistics.json").exists())
            self.assertTrue(report["leakage_check"]["passed"])


if __name__ == "__main__":
    unittest.main()
