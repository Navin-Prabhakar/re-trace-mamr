"""Unit tests for Phase 3: LLMClient, TwoAgentPipeline, and hardware diagnostics."""

import unittest
import os
import shutil
import tempfile
from unittest.mock import patch, MagicMock

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.agents.pipeline import TwoAgentPipeline


class TestPhase3Agents(unittest.TestCase):
    """Test suite for Phase 3 components."""

    def setUp(self):
        self.client = LLMClient(backend="mock")

    def test_device_info_structure(self):
        """Verifies that get_device_info returns expected hardware diagnostic keys."""
        info = LLMClient.get_device_info()
        self.assertIn("platform", info)
        self.assertIn("cuda_available", info)
        self.assertIn("device_count", info)
        self.assertIsInstance(info["cuda_available"], bool)

    def test_mock_generation_with_metadata(self):
        """Verifies that generate_with_metadata returns text and latency/token counts."""
        text, meta = self.client.generate_with_metadata(
            system_prompt="You are a helpful math agent.",
            user_prompt="Solve 2 + 2.",
        )
        self.assertTrue(len(text) > 0)
        self.assertIn("latency_s", meta)
        self.assertIn("tokens_generated", meta)
        self.assertGreaterEqual(meta["tokens_generated"], 1)

    def test_meta_thinker_metadata_capture(self):
        """Verifies that MetaThinkingAgent captures latency and token metadata."""
        meta_agent = MetaThinkingAgent(self.client)
        plan = meta_agent.plan_next_step("What is the integral of x^2?")
        self.assertIn("thought", plan)
        self.assertIn("latency_s", plan)
        self.assertIn("tokens", plan)
        self.assertIn("metadata", plan)

    def test_reasoner_answer_extraction_and_metadata(self):
        """Verifies that ReasoningAgent properly extracts answers and captures tokens."""
        # Register explicit mock response with \boxed{42}
        self.client.register_mock_response(
            "Execute your reasoning step:",
            "We calculate 6 * 7 = 42. Therefore, the answer is \\boxed{42}."
        )
        reasoner = ReasoningAgent(self.client)
        res = reasoner.reason_step(
            problem="What is 6 * 7?",
            meta_instruction="Multiply the two numbers directly.",
        )
        self.assertEqual(res["extracted_answer"], "42")
        self.assertIn("latency_s", res)
        self.assertIn("token_count", res)

    def test_two_agent_pipeline_execution(self):
        """Verifies complete end-to-end two-agent reasoning on a single problem."""
        pipeline = TwoAgentPipeline(client=self.client)
        res = pipeline.solve_problem(
            question="What is 10 + 20?",
            question_id="test-1",
            reference_answer="30",
            final_answer="30",
        )
        self.assertEqual(res["id"], "test-1")
        self.assertIn("meta_output", res)
        self.assertIn("reasoner_output", res)
        self.assertIn("extracted_answer", res)
        self.assertIn("is_correct", res)
        self.assertIn("total_tokens", res)
        self.assertIn("inference_time_s", res)

    def test_two_agent_pipeline_correct_evaluation(self):
        """Verifies that when Reasoner produces correct answer, is_correct is True."""
        mock_client = LLMClient(backend="mock")
        # Direct mock output containing #### 180
        mock_client.register_mock_response(
            "Execute your reasoning step:",
            "Step 1: 15 * 10 = 150\nStep 2: 15 * 2 = 30\nTotal: 180\n#### 180"
        )
        pipeline = TwoAgentPipeline(client=mock_client)
        res = pipeline.solve_problem(
            question="What is 15 * 12?",
            question_id=10,
            reference_answer="180",
            final_answer="180",
        )
        self.assertEqual(res["extracted_answer"], "180")
        self.assertTrue(res["is_correct"])

    def test_batch_record_evaluation(self):
        """Verifies evaluation of multiple records and metric computation."""
        pipeline = TwoAgentPipeline(client=self.client)
        records = [
            {"id": 1, "question": "Q1", "reference_answer": "10", "final_answer": "10"},
            {"id": 2, "question": "Q2", "reference_answer": "20", "final_answer": "20"},
        ]
        eval_pack = pipeline.evaluate_records(records)
        metrics = eval_pack["metrics"]
        results = eval_pack["results"]

        self.assertEqual(len(results), 2)
        self.assertEqual(metrics["total_questions"], 2)
        self.assertIn("accuracy", metrics)
        self.assertIn("total_tokens_generated", metrics)
        self.assertIn("avg_inference_time_per_q_s", metrics)

    def test_hf_fallback_aborts_by_default(self):
        """Verifies scientific runs do not silently fall back to mock when HF init fails."""
        with self.assertRaises(RuntimeError):
            LLMClient(
                backend="huggingface",
                model_name="nonexistent-org/definitely-missing-model-12345",
                local_files_only=True,
                allow_mock_fallback=False,
            )


if __name__ == "__main__":
    unittest.main()

