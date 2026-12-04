"""Unit tests for CheckpointVerifier."""

import unittest
from retrace_mamr.memory.verifier import CheckpointVerifier


class TestCheckpointVerifier(unittest.TestCase):

    def setUp(self):
        self.verifier = CheckpointVerifier()

    def test_non_empty_rejection(self):
        res = self.verifier.verify_turn(output_text="[]", turn_index=1)
        self.assertFalse(res["verification_passed"])
        self.assertFalse(res["flags"]["non_empty"])

    def test_balanced_delimiters(self):
        valid_text = "Let x = (a + b) * [c + {d}]."
        res = self.verifier.verify_turn(output_text=valid_text, turn_index=1)
        self.assertTrue(res["flags"]["balanced_delimiters"])

        unbalanced_text = "Let x = (a + b * [c + d}."
        res2 = self.verifier.verify_turn(output_text=unbalanced_text, turn_index=1)
        self.assertFalse(res2["flags"]["balanced_delimiters"])

    def test_arithmetic_verification(self):
        # Correct equation
        res_ok = self.verifier.verify_turn(
            output_text="The calculation gives: 5040 / 4 = 1260",
            turn_index=1,
            equations=["5040 / 4 = 1260"]
        )
        self.assertTrue(res_ok["flags"]["arithmetic_valid"])

        # Incorrect equation
        res_fail = self.verifier.verify_turn(
            output_text="The calculation gives: 5040 / 4 = 2520",
            turn_index=1,
            equations=["5040 / 4 = 2520"]
        )
        self.assertFalse(res_fail["flags"]["arithmetic_valid"])
        self.assertFalse(res_fail["verification_passed"])

    def test_unresolved_contradiction_detection(self):
        flawed_derivation = "For y^2 = -3x with x=4 gives y^2 = -12."
        res = self.verifier.verify_turn(output_text=flawed_derivation, turn_index=1)
        self.assertFalse(res["flags"]["no_obvious_contradiction"])


if __name__ == "__main__":
    unittest.main()

