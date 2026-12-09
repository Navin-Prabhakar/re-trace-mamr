"""ReTrace-MAMR: Selective Rollback and Verified Episodic Memory for Multi-Agent Reasoning.

Published Research & B.Tech Project Framework extending Dr. MAMR (ICLR 2026).
"""

from retrace_mamr.data_loader import DatasetLoader, DatasetRecord, GSM8KAnswerExtractor
from retrace_mamr.eval.evaluator import AnswerEvaluator
from retrace_mamr.eval.metrics import compute_evaluation_metrics

__version__ = "0.2.0"

__all__ = [
    "DatasetLoader",
    "DatasetRecord",
    "GSM8KAnswerExtractor",
    "AnswerEvaluator",
    "compute_evaluation_metrics",
]
