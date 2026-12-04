"""Unit and integration tests for Trajectory Collection, Retrospective Labeling, and Controller Training."""

import unittest
import os
import json
import shutil
from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.train.collect_logs import TrajectoryCollector
from retrace_mamr.train.train_controller import ControllerTrainer
from retrace_mamr.recovery.policy import LearnedRecoveryPolicy, ACTIONS


class TestControllerTrainingPipeline(unittest.TestCase):

    def setUp(self):
        self.test_dir = "test_run_logs"
        os.makedirs(self.test_dir, exist_ok=True)
        self.client = LLMClient(backend="mock")
        self.meta = MetaThinkingAgent(self.client)
        self.reasoner = ReasoningAgent(self.client)
        self.runner = DeliberationRunner(self.meta, self.reasoner, mode="retrace")

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_full_collection_and_backprop_training(self):
        collector = TrajectoryCollector(self.runner, log_dir=self.test_dir)
        dataset = [
            {"problem": "What is 10 + 20?", "answer": "30"},
            {"problem": "What is 7 * 8?", "answer": "56"},
            {"problem": "Solve 2*x = 10.", "answer": "5"},
        ]
        log_file = "test_trajectories.jsonl"
        rollouts = collector.collect_dataset_rollouts(dataset, output_filename=log_file)
        self.assertEqual(len(rollouts), 3)

        traj_path = os.path.join(self.test_dir, log_file)
        self.assertTrue(os.path.exists(traj_path))

        # Train policy with 2-layer backpropagation
        policy = LearnedRecoveryPolicy()
        trainer = ControllerTrainer(policy=policy, learning_rate=0.05, epochs=20)
        checkpoint_path = os.path.join(self.test_dir, "controller_model.json")
        res = trainer.train_on_trajectories(traj_path, model_save_path=checkpoint_path)

        self.assertEqual(res["status"], "success")
        self.assertGreater(res["samples"], 0)
        self.assertTrue(os.path.exists(checkpoint_path))

        # Test weight reloading
        reloaded_policy = LearnedRecoveryPolicy()
        reloaded_policy.load_weights(checkpoint_path)

        # Test prediction from state vector
        sample_features = {
            "verification_passed": 1.0,
            "confidence": 0.9,
            "disagreement": 0.0,
            "buffer_fill_ratio": 0.33,
            "num_checkpoints": 1.0,
            "causal_trend": 0.1,
            "answer_changed": 0.0,
            "budget_used_ratio": 0.1,
            "turns_used_ratio": 0.2,
            "has_finish_tag": 0.0,
        }
        action = reloaded_policy.predict_action(sample_features)
        self.assertIn(action, ACTIONS)


if __name__ == "__main__":
    unittest.main()

