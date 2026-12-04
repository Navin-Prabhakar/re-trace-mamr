"""Phase 9: Result record integrity validation."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def validate_experiment_records(
    records: List[Dict[str, Any]],
    expected_count: int | None = None,
) -> Tuple[bool, List[str]]:
    """Verify every evaluated record has valid IDs, non-negative tokens, and evaluator output."""
    errors: List[str] = []
    if not records:
        return False, ["empty_results"]

    if expected_count is not None and len(records) != expected_count:
        errors.append(f"count_mismatch:{len(records)}!={expected_count}")

    seen_ids: set[str] = set()
    for idx, rec in enumerate(records):
        pid = str(rec.get("id") or "").strip()
        if not pid:
            errors.append(f"missing_problem_id_at_{idx}")
        elif pid in seen_ids:
            errors.append(f"duplicate_problem_id:{pid}")
        seen_ids.add(pid)

        if "is_correct" not in rec:
            errors.append(f"missing_is_correct_for_{pid}")
        if int(rec.get("total_tokens", -1)) < 0:
            errors.append(f"invalid_total_tokens_for_{pid}")
        if float(rec.get("inference_time_s", -1.0)) < 0.0:
            errors.append(f"invalid_latency_for_{pid}")

    return len(errors) == 0, errors
