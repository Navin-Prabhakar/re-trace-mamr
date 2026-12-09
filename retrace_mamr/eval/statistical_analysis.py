"""Phase 9: Multi-seed aggregation and paired statistical tests."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np


def aggregate_seed_metrics(seed_values: List[float]) -> Dict[str, Any]:
    """Compute mean, std, sample count, and 95% t/normal CI across seeds."""
    n = len(seed_values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_95_halfwidth": None}
    arr = np.asarray(seed_values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci = (1.96 * std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_95_halfwidth": round(ci, 4),
    }


def paired_comparison_test(
    scores_a: List[float],
    scores_b: List[float],
) -> Dict[str, Any]:
    """Perform paired difference + McNemar/t-stat without external SciPy dependency."""
    n = min(len(scores_a), len(scores_b))
    if n < 2:
        return {
            "n_pairs": n,
            "mean_diff_b_minus_a": None,
            "t_statistic": None,
            "mcnemar_chi2": None,
            "note": "Insufficient paired samples (n < 2) for statistical comparison.",
        }

    a = np.asarray(scores_a[:n], dtype=np.float64)
    b = np.asarray(scores_b[:n], dtype=np.float64)
    diffs = b - a
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    t_stat: Optional[float] = (
        round(mean_diff / (std_diff / math.sqrt(n)), 4) if std_diff > 1e-12 else 0.0
    )

    # Discordant pairs for binary outcomes (0/1)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    mcnemar: Optional[float] = None
    if (n01 + n10) > 0:
        mcnemar = round(((abs(n01 - n10) - 1.0) ** 2) / (n01 + n10), 4) if (n01 + n10) > 1 else 0.0

    return {
        "n_pairs": n,
        "mean_diff_b_minus_a": round(mean_diff, 4),
        "t_statistic": t_stat,
        "discordant_a0_b1": n01,
        "discordant_a1_b0": n10,
        "mcnemar_chi2": mcnemar,
    }
