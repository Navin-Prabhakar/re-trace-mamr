"""Unit tests for DatasetLoader and record preprocessing (Phase 2)."""

import unittest
import os
import tempfile
import json
from unittest.mock import patch, MagicMock

from retrace_mamr.data_loader import DatasetLoader, DatasetRecord, GSM8KAnswerExtractor


class TestDataLoader(unittest.TestCase):
    """Test suite for dataset loading, field validation, and sampling."""

    def setUp(self):
        self.sample_path = os.path.join("data", "sample.jsonl")

    def test_load_sample_jsonl(self):
        """Tests loading the curated sample dataset."""
        records = DatasetLoader.load_jsonl(self.sample_path)
        self.assertGreaterEqual(len(records), 5)
        for rec in records:
            self.assertIn("id", rec)
            self.assertIn("question", rec)
            self.assertIn("reference_answer", rec)
            self.assertIn("final_answer", rec)
            self.assertTrue(len(rec["question"]) > 0)
            self.assertTrue(len(rec["final_answer"]) > 0)

    def test_field_validation_and_cleaning(self):
        """Tests that validate_record correctly extracts question and final answer."""
        valid_raw = {
            "id": 101,
            "problem": "What is 2 + 2?",
            "answer": "It is 4.\n#### 4",
        }
        rec = DatasetLoader.validate_record(valid_raw, 1)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.id, 101)
        self.assertEqual(rec.question, "What is 2 + 2?")
        self.assertEqual(rec.final_answer, "4")

    def test_missing_required_fields_handling(self):
        """Tests that records with missing question or answer are skipped with warnings."""
        missing_q = {"id": 1, "answer": "42"}
        self.assertIsNone(DatasetLoader.validate_record(missing_q, 1))

        empty_q = {"id": 2, "question": "   ", "answer": "42"}
        self.assertIsNone(DatasetLoader.validate_record(empty_q, 2))

        missing_a = {"id": 3, "question": "What is life?"}
        self.assertIsNone(DatasetLoader.validate_record(missing_a, 3))

    def test_gsm8k_answer_extractor(self):
        """Tests GSM8K #### delimiter extraction with multiple formats."""
        self.assertEqual(GSM8KAnswerExtractor.extract_final_answer("Total is 100\n#### 100"), "100")
        self.assertEqual(GSM8KAnswerExtractor.extract_final_answer("The result is #### $1,260."), "1,260")
        self.assertEqual(GSM8KAnswerExtractor.extract_final_answer("Temperature drops to #### -7 degrees."), "-7 degrees")
        self.assertEqual(GSM8KAnswerExtractor.extract_final_answer("42"), "42")

    def test_sample_limit(self):
        """Tests that limit truncates the returned records correctly."""
        records = DatasetLoader.load_jsonl(self.sample_path, limit=3)
        self.assertEqual(len(records), 3)

    def test_seed_reproducibility(self):
        """Tests that random sampling with the same seed returns identical records."""
        rec1 = DatasetLoader.load_jsonl(self.sample_path, limit=3, seed=42)
        rec2 = DatasetLoader.load_jsonl(self.sample_path, limit=3, seed=42)
        rec3 = DatasetLoader.load_jsonl(self.sample_path, limit=3, seed=99)

        self.assertEqual([r["id"] for r in rec1], [r["id"] for r in rec2])

    def test_empty_jsonl_file(self):
        """Tests loading from an empty or whitespace-only file."""
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".jsonl") as tmp:
            tmp.write("\n\n   \n")
            tmp_path = tmp.name

        try:
            records = DatasetLoader.load_jsonl(tmp_path)
            self.assertEqual(records, [])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_nonexistent_file_raises_error(self):
        """Tests that FileNotFoundError is raised for invalid paths."""
        with self.assertRaises(FileNotFoundError):
            DatasetLoader.load_jsonl("nonexistent_path_404.jsonl")

    @patch("retrace_mamr.data_loader.is_internet_available", return_value=True)
    @patch("datasets.load_dataset")
    def test_hf_dataset_mock_loader(self, mock_load_dataset, mock_online):
        """Tests Hugging Face loading with mock dataset items."""
        mock_hf_item_1 = {"question": "Q1?", "answer": "Step 1\n#### 12"}
        mock_hf_item_2 = {"question": "Q2?", "answer": "Step 2\n#### 24"}
        mock_load_dataset.return_value = [mock_hf_item_1, mock_hf_item_2]

        records = DatasetLoader.load_hf_dataset("openai/gsm8k", config="main", split="test")
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["final_answer"], "12")
        self.assertEqual(records[1]["final_answer"], "24")

    @patch("retrace_mamr.data_loader.is_internet_available", return_value=True)
    @patch("datasets.load_dataset")
    def test_load_benchmark_math500(self, mock_load_dataset, mock_online):
        """Tests load_benchmark('math500') uses HuggingFaceH4/MATH-500 without config and preserves solution/answer."""
        mock_load_dataset.return_value = [
            {"problem": "Solve x^2=4 for x>0", "solution": "Taking positive root gives x=2.", "answer": "2"}
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            records = DatasetLoader.load_benchmark("math500", split="test", limit=1, seed=42, base_dir=tmp_dir)
        mock_load_dataset.assert_called_once_with("HuggingFaceH4/MATH-500", split="test")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["final_answer"], "2")
        self.assertEqual(records[0]["reference_answer"], "Taking positive root gives x=2.")

    def test_load_benchmark_local_jsonl(self):
        """Tests load_benchmark accepts a local .jsonl path."""
        records = DatasetLoader.load_benchmark("data/math500_sample.jsonl", limit=2)
        self.assertEqual(len(records), 2)


if __name__ == "__main__":
    unittest.main()
