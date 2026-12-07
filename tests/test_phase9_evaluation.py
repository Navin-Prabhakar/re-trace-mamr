"""Phase 9 unit and integration tests for main evaluation, metrics, stats, and reporting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from phase9 import _load_yaml
from retrace_mamr.eval.agent_behavior_metrics import compute_agent_behavior_metrics
from retrace_mamr.eval.efficiency_metrics import compute_efficiency_metrics
from retrace_mamr.eval.main_evaluation import check_phase_readiness, run_main_evaluation
from retrace_mamr.eval.recovery_metrics import compute_phase9_recovery_metrics
from retrace_mamr.eval.result_validation import validate_experiment_records
from retrace_mamr.eval.statistical_analysis import (
    aggregate_seed_metrics,
    paired_comparison_test,
)


class TestPhase9Evaluation(unittest.TestCase):
    def test_metrics_and_validation(self) -> None:
        sample_results = [
            {
                "id": "1",
                "is_correct": True,
                "total_tokens": 200,
                "discarded_tokens": 40,
                "turns_executed": 2,
                "inference_time_s": 0.5,
                "recovery_action_count": 1,
                "recovery_events": [
                    {
                        "action": "ROLLBACK_1",
                        "execution_status": "succeeded",
                        "checkpoint_verification_status": "PASSED",
                        "features": {"disagreement_score": 0.6, "causal_influence": 0.8},
                    },
                    {
                        "action": "FINISH",
                        "execution_status": "succeeded",
                        "checkpoint_verification_status": "PASSED",
                        "features": {"disagreement_score": 0.1, "causal_influence": 0.9},
                    },
                ],
            },
            {
                "id": "2",
                "is_correct": False,
                "total_tokens": 300,
                "discarded_tokens": 300,
                "turns_executed": 3,
                "inference_time_s": 0.8,
                "recovery_action_count": 1,
                "recovery_events": [
                    {
                        "action": "FULL_RESTART",
                        "execution_status": "succeeded",
                        "checkpoint_verification_status": "FAILED",
                        "features": {"disagreement_score": 0.9, "causal_influence": 0.1},
                    },
                ],
            },
        ]

        ok, errs = validate_experiment_records(sample_results, expected_count=2)
        self.assertTrue(ok, errs)

        rec = compute_phase9_recovery_metrics(sample_results)
        self.assertEqual(rec["pass_at_1"], 0.5)
        self.assertEqual(rec["rollback_count"], 1)
        self.assertEqual(rec["full_restart_count"], 1)
        self.assertEqual(rec["avg_rollback_depth"], 1.0)

        eff = compute_efficiency_metrics(sample_results)
        self.assertEqual(eff["avg_tokens_per_problem"], 250.0)
        self.assertGreater(eff["avg_discarded_token_ratio"], 0.5)

        beh = compute_agent_behavior_metrics(sample_results)
        self.assertIsNotNone(beh["disagreement_mean"])
        self.assertIsNotNone(beh["causal_influence_mean"])

    def test_statistical_aggregation_and_paired_test(self) -> None:
        agg = aggregate_seed_metrics([0.5, 0.7, 0.6])
        self.assertEqual(agg["n"], 3)
        self.assertAlmostEqual(agg["mean"], 0.6, places=4)
        self.assertGreater(agg["std"], 0.0)

        pt = paired_comparison_test([0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(pt["n_pairs"], 4)
        self.assertEqual(pt["discordant_a0_b1"], 2)

    def test_readiness_check(self) -> None:
        rep = check_phase_readiness("checkpoints/does_not_exist")
        self.assertFalse(rep["phase8_learned_controller_ready"])

    def test_end_to_end_smoke_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eval_cfg = _load_yaml("configs/main_evaluation.yaml")
            abl_cfg = _load_yaml("configs/ablations.yaml")
            eval_cfg["model"]["backend"] = "mock"
            eval_cfg["model"]["device"] = "cpu"
            eval_cfg["dataset"]["name"] = "sample"
            eval_cfg["dataset"]["num_questions"] = 2
            eval_cfg["dataset"]["seeds"] = [42, 123]
            eval_cfg["methods"] = ["rema", "full_restart", "heuristic", "learned_controller"]
            eval_cfg["learned_controller_checkpoint"] = "checkpoints/missing_ckpt"
            eval_cfg["output_dir"] = tmp
            abl_cfg["ablations"] = abl_cfg["ablations"][:2]

            out = run_main_evaluation(eval_cfg, abl_cfg, run_ablations=True)
            self.assertIn("learned_controller", out["baseline_summary"]["incomplete_methods"])
            self.assertTrue(Path(out["artifacts"]["report_path"]).exists())
            self.assertGreaterEqual(len(out["artifacts"]["csv_tables"]), 2)
            self.assertGreaterEqual(len(out["artifacts"]["plots"]), 5)

            # Verify overwrite=True re-runs instead of silently keeping stale raw JSONs
            raw_rema = Path(tmp) / "raw" / "sample" / "rema_seed42.json"
            raw_rema.write_text('{"results": []}', encoding="utf-8")
            out_overwrite = run_main_evaluation(eval_cfg, abl_cfg, run_ablations=False, overwrite=True)
            self.assertEqual(out_overwrite["baseline_summary"]["num_problems"], 2)
            self.assertEqual(len(__import__("json").loads(raw_rema.read_text(encoding="utf-8"))["results"]), 2)


if __name__ == "__main__":
    unittest.main()
