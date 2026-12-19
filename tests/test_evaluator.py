"""Unit tests for AnswerEvaluator and evaluation metrics (Phase 2)."""

import unittest
from retrace_mamr.eval.evaluator import AnswerEvaluator
from retrace_mamr.eval.metrics import compute_evaluation_metrics


class TestAnswerEvaluator(unittest.TestCase):
    """Test suite for answer extraction, normalization, equivalence, and metrics."""

    def test_extract_gsm8k_format(self):
        """Tests extraction from GSM8K '#### <ans>' format."""
        text = "First we calculate 15 * 10 = 150. Then 15 * 2 = 30. Adding them gives 180.\n#### 180"
        self.assertEqual(AnswerEvaluator.extract_answer(text), "180")

    def test_extract_boxed_format(self):
        """Tests extraction from LaTeX \\boxed{...} format."""
        text = "The solution simplifies to \\boxed{48.5}."
        self.assertEqual(AnswerEvaluator.extract_answer(text), "48.5")

    def test_extract_final_answer_marker(self):
        """Tests extraction from 'Final Answer: <ans>' format."""
        text = "After full computation, Final Answer: 1,500."
        self.assertEqual(AnswerEvaluator.extract_answer(text), "1,500")

    def test_extract_the_answer_is_marker(self):
        """Tests extraction from 'The answer is <ans>' format."""
        text = "Therefore, the answer is -7 degrees."
        self.assertEqual(AnswerEvaluator.extract_answer(text), "-7")

    def test_avoid_intermediate_reasoning_numbers(self):
        """Tests that intermediate numbers mentioned earlier are not picked over explicit final answers."""
        reasoning = (
            "We have 4 apples costing $2 each, so 4 * 2 = 8. "
            "We have 3 oranges costing $3 each, so 3 * 3 = 9. "
            "Total is 8 + 9 = 17. The answer is 17"
        )
        extracted = AnswerEvaluator.extract_answer(reasoning)
        self.assertEqual(extracted, "17")

    def test_normalization(self):
        """Tests normalization of commas, decimals, signs, and dollar signs."""
        # Commas
        self.assertEqual(AnswerEvaluator.normalize_answer("1,500"), "1500")
        self.assertEqual(AnswerEvaluator.normalize_answer("1,234,567"), "1234567")
        # Dollar signs
        self.assertEqual(AnswerEvaluator.normalize_answer("$180"), "180")
        # Decimal zeros
        self.assertEqual(AnswerEvaluator.normalize_answer("180.0"), "180")
        self.assertEqual(AnswerEvaluator.normalize_answer("180.00"), "180")
        self.assertEqual(AnswerEvaluator.normalize_answer("48.50"), "48.5")
        # Negative signs
        self.assertEqual(AnswerEvaluator.normalize_answer("-7"), "-7")
        self.assertEqual(AnswerEvaluator.normalize_answer("−7"), "-7")

    def test_mathematical_equivalence(self):
        """Tests is_correct across various numerical and mathematical formats."""
        # Exact integer
        self.assertTrue(AnswerEvaluator.is_correct("180", "180"))
        # Comma vs plain
        self.assertTrue(AnswerEvaluator.is_correct("1,500", "1500"))
        self.assertTrue(AnswerEvaluator.is_correct("1500", "1,500"))
        # Decimal float
        self.assertTrue(AnswerEvaluator.is_correct("48.5", "48.50"))
        self.assertTrue(AnswerEvaluator.is_correct("48.500", "48.5"))
        # Negative numbers
        self.assertTrue(AnswerEvaluator.is_correct("-7", "-7"))
        self.assertTrue(AnswerEvaluator.is_correct("−7", "-7"))
        # Full reasoning against reference with marker
        pred_text = "Step by step solution... Final Answer: 180"
        ref_text = "15 * 12 = 180\n#### 180"
        self.assertTrue(AnswerEvaluator.is_correct(pred_text, ref_text))
        # LaTeX unit wrappers and spacing (e.g., GSM8K Qwen outputs)
        self.assertTrue(AnswerEvaluator.is_correct(r"\boxed{5 \, \text{hours}}", "5"))
        self.assertTrue(AnswerEvaluator.is_correct(r"5 \text{ hours}", "5"))
        self.assertTrue(AnswerEvaluator.is_correct(r"\boxed{72\text{ clips}}", "72"))
        self.assertEqual(AnswerEvaluator.normalize_answer(r"\text{yes}"), "yes")
        self.assertEqual(AnswerEvaluator.normalize_answer(r"4\sqrt{3}"), "4sqrt(3)")
        # Incorrect answers
        self.assertFalse(AnswerEvaluator.is_correct("181", "180"))
        self.assertFalse(AnswerEvaluator.is_correct("7", "-7"))

    def test_empty_and_malformed_inputs(self):
        """Tests safe handling of empty or None inputs."""
        self.assertIsNone(AnswerEvaluator.extract_answer(None))
        self.assertIsNone(AnswerEvaluator.extract_answer(""))
        self.assertIsNone(AnswerEvaluator.extract_answer("     "))
        self.assertEqual(AnswerEvaluator.normalize_answer(None), "")
        self.assertEqual(AnswerEvaluator.normalize_answer(""), "")
        self.assertFalse(AnswerEvaluator.is_correct(None, "180"))
        self.assertFalse(AnswerEvaluator.is_correct("180", None))
        self.assertFalse(AnswerEvaluator.is_correct("", ""))

    def test_compute_evaluation_metrics_normal(self):
        """Tests metrics computation on a sample result list."""
        records = [
            {"id": 1, "is_correct": True},
            {"id": 2, "is_correct": True},
            {"id": 3, "is_correct": False},
            {"id": 4, "is_correct": True},
        ]
        metrics = compute_evaluation_metrics(records)
        self.assertEqual(metrics["total_questions"], 4)
        self.assertEqual(metrics["correct_answers"], 3)
        self.assertEqual(metrics["incorrect_answers"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 75.0)
        self.assertIn("75.00%", metrics["summary"])

    def test_compute_evaluation_metrics_empty(self):
        """Tests safe handling of empty dataset without division by zero."""
        metrics = compute_evaluation_metrics([])
        self.assertEqual(metrics["total_questions"], 0)
        self.assertEqual(metrics["correct_answers"], 0)
        self.assertEqual(metrics["incorrect_answers"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)

    def test_escaped_currency_and_safe_eval_regression(self):
        """Tests escaped currency, fractions, and AST safety against arbitrary code strings."""
        from retrace_mamr.eval.math_eval import safe_eval_numeric
        self.assertTrue(AnswerEvaluator.is_correct(r"\$1,150", "1150"))
        self.assertTrue(AnswerEvaluator.is_correct(r"\frac{3}{4}", "0.75"))
        self.assertIsNone(safe_eval_numeric("__import__('os').system('echo pwned')"))
        self.assertIsNone(safe_eval_numeric("2**10000"))
        self.assertAlmostEqual(safe_eval_numeric("4*sqrt(9) + 1/2"), 12.5)


if __name__ == "__main__":
    unittest.main()

