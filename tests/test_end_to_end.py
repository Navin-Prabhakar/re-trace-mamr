"""End-to-End integration tests reproducing Paper Case Studies and Ablation runs."""

import unittest
from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.experiments.reproduce import run_benchmark_comparison
from retrace_mamr.experiments.ablation import run_ablation_suite


class TestEndToEndDeliberation(unittest.TestCase):

    def test_case_study_ellipse_retrace(self):
        """Reproduces Case Study from Dr. MAMR Appendix D: Permutations of 'ELLIPSE'."""
        client = LLMClient(backend="mock")

        # Mock trajectory steps:
        # Turn 1 Meta: count letters and repetitions
        client.register_mock_response(
            "What is the next directive",
            "To determine the number of ways to arrange ELLIPSE, first count total letters and identify repeated letters."
        )
        # Turn 1 Reasoner: counts 7 letters, E twice, L twice
        client.register_mock_response(
            "Execute your reasoning step",
            "The word ELLIPSE consists of 7 letters: E, L, L, I, P, S, E. 'E' appears 2 times, 'L' appears 2 times. Using formula 7! / (2! * 2!): 5040 / 4 = 1260. \\boxed{1260}"
        )
        # Turn 2 Meta: Confirm solution with [FINISH]
        client.register_mock_response(
            "What is the next directive",
            "Great job walking through the multiset formula! The distinct arrangements equal 1260. [FINISH]"
        )

        meta = MetaThinkingAgent(client)
        reasoner = ReasoningAgent(client)
        runner = DeliberationRunner(meta_agent=meta, reasoning_agent=reasoner, mode="retrace")

        problem = "Determine the number of ways to arrange the letters of the word 'ELLIPSE'."
        res = runner.run_problem(problem, ground_truth="1260")

        self.assertTrue(res["is_correct"])
        self.assertEqual(res["final_answer"], "1260")
        self.assertGreater(res["tokens_generated"], 0)
        self.assertIn("FINISH", res["actions_taken"])

    def test_case_study_quadrilateral_selective_recovery(self):
        """Reproduces Case Study from Dr. MAMR Appendix H.8: Quadrilateral Area with recovery."""
        client = LLMClient(backend="mock")

        # Turn 1 Meta: Decompose parabolas and circle
        client.register_mock_response(
            "What is the next directive",
            "Substitute y^2 = 3x and y^2 = -3x into x^2 + y^2 = 4 to find intersection points."
        )
        # Turn 1 Reasoner: calculates x=1, x=-4 (y^2=-12 extraneous). Includes initial checkpoint.
        client.register_mock_response(
            "Execute your reasoning step",
            "For y^2 = 3x: x^2 + 3x = 4 gives x = 1. Intersection points are (1, sqrt(3)) and (1, -sqrt(3))."
        )
        # Turn 2 Meta: Points form rectangle
        client.register_mock_response(
            "What is the next directive",
            "Check symmetric points from y^2 = -3x as well."
        )
        # Turn 2 Reasoner: Deliberation restart/rollback to combine four symmetric points
        client.register_mock_response(
            "Execute your reasoning step",
            "<restart> Decision: Combine all symmetric vertices: (1, sqrt(3)), (1, -sqrt(3)), (-1, sqrt(3)), (-1, -sqrt(3)). Area = 2 * 2*sqrt(3) = 4*sqrt(3). \\boxed{4\\sqrt{3}}"
        )
        # Turn 3 Meta: Confirm with [FINISH]
        client.register_mock_response(
            "What is the next directive",
            "The area is confirmed to be 4*sqrt(3). [FINISH]"
        )

        meta = MetaThinkingAgent(client)
        reasoner = ReasoningAgent(client)
        runner = DeliberationRunner(meta_agent=meta, reasoning_agent=reasoner, mode="retrace")

        problem = "Find the area of the quadrilateral formed by y^2 = 3x, y^2 = -3x and x^2 + y^2 = 4."
        res = runner.run_problem(problem, ground_truth=r"4\sqrt{3}")

        self.assertTrue(res["is_correct"])
        self.assertEqual(res["final_answer"], r"4\sqrt{3}")
        # Verify that selective recovery took place instead of catastrophic failure
        self.assertTrue(any(a.startswith("ROLLBACK") or a == "FULL_RESTART" for a in res["actions_taken"]))

    def test_reproduce_runner_execution(self):
        dataset = [
            {"problem": "What is 10 + 20?", "answer": "30"},
            {"problem": "What is 5 * 6?", "answer": "30"},
        ]
        results = run_benchmark_comparison(dataset, backend="mock", seeds=[42])
        self.assertIn("rema", results)
        self.assertIn("dr_mamr", results)
        self.assertIn("retrace", results)

    def test_ablation_suite_execution(self):
        dataset = [{"problem": "Calculate 8 * 8.", "answer": "64"}]
        results = run_ablation_suite(dataset, backend="mock")
        self.assertIn("full_retrace", results)
        self.assertIn("w_o_verification", results)
        self.assertIn("memory_k_1", results)


if __name__ == "__main__":
    unittest.main()

