"""Unit tests for MathEvaluator and answer normalization."""

import unittest
from retrace_mamr.eval.math_eval import MathEvaluator


class TestMathEvaluator(unittest.TestCase):

    def test_extract_boxed_answer(self):
        self.assertEqual(MathEvaluator.extract_boxed_answer(r"Therefore the answer is \boxed{1260}."), "1260")
        self.assertEqual(MathEvaluator.extract_boxed_answer(r"Final: \boxed{4\sqrt{3}}"), r"4\sqrt{3}")
        self.assertEqual(MathEvaluator.extract_boxed_answer(r"\boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(MathEvaluator.extract_boxed_answer(r"Answer: 42"), "42")
        self.assertIsNone(MathEvaluator.extract_boxed_answer("No answer here"))

    def test_normalize_math_string(self):
        norm = MathEvaluator.normalize_math_string(r"\frac{5040}{4}")
        self.assertEqual(norm, "(5040)/(4)")

    def test_is_math_equivalent_numeric(self):
        self.assertTrue(MathEvaluator.is_math_equivalent("1260", "1260"))
        self.assertTrue(MathEvaluator.is_math_equivalent("1260.0", "1260"))
        self.assertTrue(MathEvaluator.is_math_equivalent(r"\frac{4}{2}", "2"))
        self.assertTrue(MathEvaluator.is_math_equivalent(r"4\sqrt{3}", "4*sqrt(3)"))
        self.assertFalse(MathEvaluator.is_math_equivalent("2520", "1260"))


if __name__ == "__main__":
    unittest.main()

