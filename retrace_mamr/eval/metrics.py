"""Evaluation metrics computation for ReTrace-MAMR (Phase 2).

Computes Pass@1 accuracy, question-level correctness details, and formatted summaries.
"""

from typing import List, Dict, Any, Optional
import json


def compute_evaluation_metrics(
    evaluation_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes comprehensive evaluation metrics from a list of question evaluation results.
    
    Args:
        evaluation_records: List of dictionaries, each containing:
            - 'id': question identifier
            - 'is_correct': bool
            - optional 'question', 'extracted_prediction', 'final_answer', etc.
            
    Returns:
        Dictionary containing:
            - total_questions: int
            - correct_answers: int
            - incorrect_answers: int
            - accuracy: float (percentage 0.0 - 100.0)
            - pass_at_1: float
            - per_question_results: List[Dict[str, Any]]
            - summary: str
    """
    total = len(evaluation_records)
    
    # Safe empty dataset handling
    if total == 0:
        return {
            "total_questions": 0,
            "correct_answers": 0,
            "incorrect_answers": 0,
            "accuracy": 0.0,
            "pass_at_1": 0.0,
            "per_question_results": [],
            "summary": "Empty evaluation dataset: 0 questions evaluated.",
        }

    correct_count = sum(1 for rec in evaluation_records if rec.get("is_correct") is True)
    incorrect_count = total - correct_count
    accuracy = (correct_count / total) * 100.0

    summary_str = (
        f"Evaluation Summary: {correct_count}/{total} questions correct "
        f"({accuracy:.2f}% accuracy / Pass@1)"
    )

    return {
        "total_questions": total,
        "correct_answers": correct_count,
        "incorrect_answers": incorrect_count,
        "accuracy": round(accuracy, 2),
        "pass_at_1": round(accuracy, 2),
        "per_question_results": evaluation_records,
        "summary": summary_str,
    }


def format_metrics_table(metrics: Dict[str, Any], max_rows: int = 10) -> str:
    """Formats metrics as a clean, readable ASCII summary table."""
    lines = []
    lines.append("=" * 68)
    lines.append("           ReTrace-MAMR Phase 2: Evaluation Metrics Report")
    lines.append("=" * 68)
    lines.append(f" Total Questions Evaluated : {metrics.get('total_questions', 0)}")
    lines.append(f" Correct Answers           : {metrics.get('correct_answers', 0)}")
    lines.append(f" Incorrect Answers         : {metrics.get('incorrect_answers', 0)}")
    lines.append(f" Accuracy / Pass@1         : {metrics.get('accuracy', 0.0):.2f}%")
    lines.append("-" * 68)

    per_q = metrics.get("per_question_results", [])
    if per_q:
        lines.append(f"{'ID':<6} | {'Predicted':<18} | {'Reference':<18} | {'Result':<8}")
        lines.append("-" * 68)
        for row in per_q[:max_rows]:
            qid = str(row.get("id", "-"))[:5]
            pred = str(
                row.get("extracted_prediction")
                or row.get("extracted_answer")
                or row.get("normalized_prediction")
                or "-"
            )[:16]
            ref = str(row.get("final_answer") or row.get("normalized_reference") or "-")[:16]
            status = "PASS [OK]" if row.get("is_correct") else "FAIL [X]"
            lines.append(f"{qid:<6} | {pred:<18} | {ref:<18} | {status:<8}")
        
        if len(per_q) > max_rows:
            lines.append(f"... and {len(per_q) - max_rows} more records.")
    lines.append("=" * 68)
    return "\n".join(lines)

