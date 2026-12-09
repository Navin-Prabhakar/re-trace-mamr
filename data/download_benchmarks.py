"""Benchmark dataset preparation and verification script following Section 18 of the Research Guide."""

import os
import json
from typing import List, Dict, Any

SOURCES = {
    "DeepScaleR-Preview": {
        "url": "https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset",
        "license": "MIT",
        "description": "Primary training dataset (~40,000 problem-solution pairs)",
    },
    "MATH500": {
        "url": "https://github.com/hendrycks/math",
        "license": "Public derivative",
        "description": "500 challenging multi-step math competition problems",
    },
    "GSM8K": {
        "url": "https://github.com/openai/grade-school-math",
        "license": "MIT",
        "description": "Grade school arithmetic and word problems (1,319 test)",
    },
    "AIME24": {
        "url": "https://huggingface.co/datasets/AI-MO/aimo-validation-aime",
        "license": "Public access",
        "description": "AIME competition problems (integer answers 000-999)",
    },
}


def create_sample_eval_sets(data_dir: str = "data"):
    """Creates local benchmark evaluation fixtures for offline testing."""
    os.makedirs(data_dir, exist_ok=True)

    # GSM8K Curated Sample
    gsm8k_samples = [
        {
            "problem": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
            "answer": "72",
            "benchmark": "GSM8K",
        },
        {
            "problem": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
            "answer": "10",
            "benchmark": "GSM8K",
        },
        {
            "problem": "James runs 3 miles a day for 4 days a week. If he runs 12 weeks, how many total miles did he run?",
            "answer": "144",
            "benchmark": "GSM8K",
        },
    ]

    # MATH500 Curated Sample
    math500_samples = [
        {
            "problem": "Determine the number of ways to arrange the letters of the word 'ELLIPSE'.",
            "answer": "1260",
            "benchmark": "MATH500",
        },
        {
            "problem": "Find the area of the quadrilateral formed by the intersection points of the parabolas y^2 = 3x, y^2 = -3x, and the circle x^2 + y^2 = 4.",
            "answer": "4\\sqrt{3}",
            "benchmark": "MATH500",
        },
        {
            "problem": "What is the remainder when 3^{2023} is divided by 5?",
            "answer": "2",
            "benchmark": "MATH500",
        },
    ]

    with open(os.path.join(data_dir, "gsm8k_sample.jsonl"), "w", encoding="utf-8") as f:
        for s in gsm8k_samples:
            f.write(json.dumps(s) + "\n")

    with open(os.path.join(data_dir, "math500_sample.jsonl"), "w", encoding="utf-8") as f:
        for s in math500_samples:
            f.write(json.dumps(s) + "\n")

    with open(os.path.join(data_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(SOURCES, f, indent=2)

    print(f"Sample benchmark evaluation datasets saved in '{data_dir}/'")


if __name__ == "__main__":
    create_sample_eval_sets()

