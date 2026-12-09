"""Deterministic Checkpoint Verifier and Eligibility Engine for ReTrace-MAMR (Phase 1 & Phase 5).

Strictly avoids generic learned PRMs to prevent reward hacking collapse
as identified in Dr. MAMR (ICLR 2026, Appendix G).
Uses safe AST-based arithmetic evaluation (no unrestricted eval()) and
conservative eligibility rules.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import ast
import json
import math
import operator
import re
import time
import logging

from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.eval.evaluator import AnswerEvaluator

logger = logging.getLogger("ReTrace-CheckpointVerifier")

VERIFIER_VERSION = "1.0.0"
VALID_STATUSES = ("NOT_CHECKED", "PENDING", "PASSED", "FAILED")

# Safe binary and unary operators for AST arithmetic evaluation
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


_ARITH_LATEX_UNIT_RE = re.compile(r"(?<=\d)\s*(?:\\,|\\;|\\!|\\quad|\\qquad)?\s*\\(?:text|mathrm|textbf|mbox|mathit)\{[^{}]*\}")
_ARITH_BARE_UNIT_RE = re.compile(
    r"(?<=\d)\s+(?!(?:sqrt|sin|cos|tan|log|ln|exp|abs|mod|pi|inf|nan|and|or)\b)[a-zA-Z]{2,}(?:/[a-zA-Z]+)?\b"
)


def safe_eval_arithmetic(expr: str) -> Tuple[bool, Optional[float], str]:
    """Safely parses and evaluates a pure arithmetic expression using Python AST.

    Returns:
        (supported_and_valid, numeric_value_or_None, reason_tag)
        - If syntax error or division by zero: (False, None, reason)
        - If unsupported symbols/functions/variables: (True, None, "unsupported_symbolic")
        - If valid arithmetic: (True, float_value, "ok")
    """
    if not expr or not str(expr).strip():
        return False, None, "empty_expression"

    clean = str(expr).strip()
    # Strip unit annotations attached directly to numeric values (e.g., "10 \, \text{mph}", "3 hours")
    clean = clean.replace(r"\$", "")
    clean = _ARITH_LATEX_UNIT_RE.sub("", clean)
    clean = re.sub(r"\\(?:,|;|!|quad|qquad)", "", clean)
    clean = _ARITH_BARE_UNIT_RE.sub("", clean)
    # Normalize common LaTeX arithmetic wrappers before AST parsing
    clean = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", clean)
    clean = clean.replace(r"\times", "*").replace(r"\cdot", "*").replace(r"\div", "/")
    clean = clean.replace(r"\left", "").replace(r"\right", "").replace("{,}", ",")
    clean = clean.replace("×", "*").replace("÷", "/").replace("−", "-")
    clean = clean.replace("$", "").replace(",", "").strip()
    clean = re.sub(r"\^", "**", clean)

    # Reject non-ASCII or obviously invalid operator sequences early if purely numeric
    if re.search(r"[a-zA-Z_\\]", clean):
        # Contains variables, units, or unsupported LaTeX commands (e.g., x, sqrt, \pi)
        return True, None, "unsupported_symbolic"

    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError:
        return False, None, "syntax_error"

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent_too_large")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division_by_zero")
            return float(_BIN_OPS[type(node.op)](left, right))
        raise TypeError(f"unsupported_ast_node:{type(node).__name__}")

    try:
        val = _eval_node(tree)
        if not math.isfinite(val):
            return False, None, "non_finite_result"
        return True, val, "ok"
    except ZeroDivisionError:
        return False, None, "division_by_zero"
    except (SyntaxError, ValueError):
        return False, None, "invalid_arithmetic"
    except TypeError:
        return True, None, "unsupported_symbolic"


@dataclass
class VerificationResult:
    """Structured Phase 5 verification outcome for an EpisodicCheckpoint."""

    checkpoint_id: str
    problem_id: str
    verification_status: str = "NOT_CHECKED"
    verification_reasons: List[str] = field(default_factory=list)
    verification_checks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    verification_confidence: Optional[float] = None  # Heuristic check-pass ratio (NOT calibrated probability)
    eligible_for_recovery: bool = False
    verification_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    verifier_version: str = VERIFIER_VERSION
    duration_ms: float = 0.0
    missing_signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerificationResult":
        return cls(**data)


# ---------------------------------------------------------------------------
# Independent, reusable verification check functions (Checks 1 - 5)
# ---------------------------------------------------------------------------

def check_structural_validity(checkpoint: EpisodicCheckpoint) -> Dict[str, Any]:
    """Check 1: Validates required fields, types, token position, and JSON serializability."""
    reasons: List[str] = []
    if not isinstance(checkpoint, EpisodicCheckpoint):
        return {"status": "FAILED", "passed": False, "reasons": ["invalid_checkpoint_object"]}

    if not checkpoint.checkpoint_id or not str(checkpoint.checkpoint_id).strip():
        reasons.append("missing_checkpoint_id")
    if not checkpoint.problem_id or not str(checkpoint.problem_id).strip():
        reasons.append("missing_problem_id")
    if not isinstance(checkpoint.turn_index, int) or checkpoint.turn_index < 0:
        reasons.append("invalid_turn_id")
    if not checkpoint.agent_role or str(checkpoint.agent_role) not in ("meta-thinker", "reasoner"):
        reasons.append("invalid_agent_role")
    if not isinstance(checkpoint.token_offset, int) or checkpoint.token_offset < 0:
        reasons.append("invalid_token_position")
    if not isinstance(checkpoint.key_facts, list):
        reasons.append("invalid_key_facts_type")
    if not isinstance(checkpoint.equations, list):
        reasons.append("invalid_equations_type")
    if checkpoint.extracted_answer is not None and not isinstance(checkpoint.extracted_answer, str):
        reasons.append("invalid_answer_belief_type")

    text_body = (checkpoint.compact_summary or checkpoint.raw_content or "").strip()
    if not text_body or text_body in ("[]", "{}", "None", "[FINISH]"):
        reasons.append("empty_reasoning_content")

    try:
        json.dumps(checkpoint.metadata or {})
    except (TypeError, ValueError):
        reasons.append("non_serializable_metadata")

    if reasons:
        return {"status": "FAILED", "passed": False, "reasons": reasons}
    return {"status": "PASSED", "passed": True, "reasons": ["structural_valid"]}


def _evaluate_binary_equality(
    lhs_str: str,
    rhs_str: str,
    eq_label: str,
    tolerance: float,
) -> Dict[str, Any]:
    """Evaluates a single `lhs = rhs` equality via safe AST arithmetic."""
    lhs_ok, lhs_val, lhs_reason = safe_eval_arithmetic(lhs_str)
    rhs_ok, rhs_val, rhs_reason = safe_eval_arithmetic(rhs_str)

    if not lhs_ok or not rhs_ok:
        return {
            "equation": eq_label,
            "status": "FAILED",
            "reason": f"invalid_expression:{lhs_reason if not lhs_ok else rhs_reason}",
        }
    if lhs_val is None or rhs_val is None:
        return {
            "equation": eq_label,
            "status": "PENDING",
            "reason": "unsupported_symbolic_expression",
        }
    if math.isclose(lhs_val, rhs_val, rel_tol=tolerance, abs_tol=tolerance):
        return {
            "equation": eq_label,
            "status": "PASSED",
            "reason": "arithmetic_consistent",
            "lhs_val": lhs_val,
            "rhs_val": rhs_val,
        }
    return {
        "equation": eq_label,
        "status": "FAILED",
        "reason": f"arithmetic_mismatch:{lhs_val}!={rhs_val}",
    }


def check_mathematical_expressions(
    checkpoint: EpisodicCheckpoint,
    tolerance: float = 1e-4,
) -> Dict[str, Any]:
    """Check 2: Safe AST parsing and deterministic evaluation of recorded equations."""
    equations = checkpoint.equations or []
    if not equations:
        return {
            "status": "PENDING",
            "passed": False,
            "reasons": ["no_equations_to_verify"],
            "equation_details": [],
        }

    details: List[Dict[str, Any]] = []
    any_failed = False
    verified_count = 0

    for eq in equations:
        if not isinstance(eq, str) or "=" not in eq:
            details.append({"equation": str(eq), "status": "PENDING", "reason": "not_equality"})
            continue

        parts = [p.strip() for p in eq.split("=")]
        if len(parts) == 2:
            res = _evaluate_binary_equality(parts[0], parts[1], eq, tolerance)
            details.append(res)
            if res["status"] == "FAILED":
                any_failed = True
            elif res["status"] == "PASSED":
                verified_count += 1
        else:
            # Evaluate adjacent pairs in chained equalities (e.g., "Distance = 10 * 3 = 30")
            for i in range(len(parts) - 1):
                pair_str = f"{parts[i]} = {parts[i + 1]}"
                res = _evaluate_binary_equality(parts[i], parts[i + 1], pair_str, tolerance)
                details.append(res)
                if res["status"] == "FAILED":
                    any_failed = True
                elif res["status"] == "PASSED":
                    verified_count += 1

    if any_failed:
        return {"status": "FAILED", "passed": False, "reasons": ["mathematical_check_failed"], "equation_details": details}
    if verified_count == 0:
        return {"status": "PENDING", "passed": False, "reasons": ["symbolic_or_partial_math_pending"], "equation_details": details}
    return {"status": "PASSED", "passed": True, "reasons": [f"verified_{verified_count}_equations"], "equation_details": details}


def check_deterministic_answers(
    checkpoint: EpisodicCheckpoint,
    math_check: Optional[Dict[str, Any]] = None,
    tolerance: float = 1e-4,
) -> Dict[str, Any]:
    """Check 3: Verifies answer_belief against the checkpoint's own deterministic calculation.

    Never reads benchmark ground-truth labels (zero test-label leakage).
    """
    ans = checkpoint.extracted_answer
    eq_details = (math_check or {}).get("equation_details", [])
    verified_eqs = [d for d in eq_details if d.get("status") == "PASSED" and "rhs_val" in d]

    if ans is None or not str(ans).strip():
        if verified_eqs:
            return {
                "status": "PASSED",
                "passed": True,
                "reasons": ["intermediate_verified_calculations"],
            }
        return {"status": "PENDING", "passed": False, "reasons": ["no_answer_belief_recorded"]}

    if not verified_eqs:
        # Answer belief exists, but no deterministic arithmetic equation backs it up
        norm = AnswerEvaluator.normalize_answer(str(ans))
        if not norm:
            return {"status": "FAILED", "passed": False, "reasons": ["empty_normalized_answer_belief"]}
        return {"status": "PENDING", "passed": False, "reasons": ["answer_lacks_deterministic_backing"]}

    # Compare answer_belief against verified equation results (supporting final + sanity-check steps)
    norm_ans = AnswerEvaluator.normalize_answer(str(ans))
    ans_ok, ans_val, _ = safe_eval_arithmetic(norm_ans or str(ans))
    rhs_vals = [d["rhs_val"] for d in verified_eqs]
    lhs_vals = [d["lhs_val"] for d in verified_eqs if "lhs_val" in d]

    if ans_ok and ans_val is not None:
        if any(math.isclose(ans_val, v, rel_tol=tolerance, abs_tol=tolerance) for v in rhs_vals + lhs_vals):
            return {"status": "PASSED", "passed": True, "reasons": ["answer_matches_verified_calculation"]}
        return {
            "status": "FAILED",
            "passed": False,
            "reasons": [f"answer_mismatch_with_last_equation:{ans_val}!={rhs_vals[-1]}"],
        }

    # Try Phase 2 AnswerEvaluator equivalence against normalized numeric values
    if any(AnswerEvaluator.is_correct(str(ans), str(v), tolerance=tolerance) for v in rhs_vals):
        return {"status": "PASSED", "passed": True, "reasons": ["answer_equivalent_via_evaluator"]}

    return {"status": "PENDING", "passed": False, "reasons": ["answer_not_deterministically_comparable"]}


def check_internal_consistency(checkpoint: EpisodicCheckpoint) -> Dict[str, Any]:
    """Check 4: Detects internal contradictions across facts, equations, and domain constraints."""
    text = f"{checkpoint.compact_summary}\n" + "\n".join(checkpoint.key_facts or [])
    if not text.strip() and not checkpoint.equations:
        return {"status": "PENDING", "passed": False, "reasons": ["insufficient_evidence_for_consistency"]}

    # 1. Check unresolved real-domain contradiction (e.g., y^2 = -12)
    if re.search(r"[a-zA-Z]\^2\s*=\s*-\d+", text):
        low = text.lower()
        if "contradiction" not in low and "no real" not in low and "extraneous" not in low:
            return {"status": "FAILED", "passed": False, "reasons": ["unresolved_negative_square_contradiction"]}

    # 2. Check conflicting variable assignments across key_facts / equations (e.g., "x = 5" and "x = 9")
    assignments: Dict[str, List[str]] = {}
    for item in list(checkpoint.key_facts or []) + list(checkpoint.equations or []):
        m = re.fullmatch(r"\s*([a-zA-Z][a-zA-Z0-9_]*)\s*=\s*([-+]?\d+(?:\.\d+)?)\s*", str(item))
        if m:
            var_name, val_str = m.group(1).lower(), AnswerEvaluator.normalize_answer(m.group(2))
            assignments.setdefault(var_name, [])
            if val_str not in assignments[var_name]:
                assignments[var_name].append(val_str)

    conflicts = [f"{k}:{vals}" for k, vals in assignments.items() if len(vals) > 1]
    if conflicts:
        return {
            "status": "FAILED",
            "passed": False,
            "reasons": [f"contradictory_assignments:{','.join(conflicts)}"],
        }

    return {"status": "PASSED", "passed": True, "reasons": ["no_internal_contradiction_detected"]}


def collect_supporting_signals(checkpoint: EpisodicCheckpoint) -> Dict[str, Any]:
    """Check 5: Records causal influence & disagreement signals without treating them as proof."""
    missing: List[str] = []
    if checkpoint.causal_influence is None:
        missing.append("causal_influence")
    if checkpoint.disagreement_score is None:
        missing.append("agent_disagreement")
    if checkpoint.confidence is None:
        missing.append("confidence")

    agreement_note = "unavailable"
    if checkpoint.disagreement_score is not None:
        agreement_note = "high_agreement" if checkpoint.disagreement_score < 0.3 else "divergent"

    return {
        "status": "RECORDED",
        "causal_influence": checkpoint.causal_influence,
        "agent_disagreement": checkpoint.disagreement_score,
        "agent_agreement_label": agreement_note,
        "missing_signals": missing,
        "note": "Supporting features only; not proof of mathematical correctness.",
    }


# ---------------------------------------------------------------------------
# Explicit Eligibility Policy (Part 5)
# ---------------------------------------------------------------------------

def is_checkpoint_eligible(
    checkpoint: EpisodicCheckpoint,
    verification_result: VerificationResult,
    eligibility_config: Optional[Dict[str, Any]] = None,
) -> bool:
    """Determines conservatively whether a checkpoint is eligible for future recovery.

    Rules:
    - PASSED + structurally valid -> True
    - FAILED / PENDING / NOT_CHECKED -> False by default
    - High confidence alone NEVER overrides a FAILED or PENDING check.
    """
    cfg = eligibility_config or {}
    require_passed = cfg.get("require_passed_status", True)
    allow_pending = cfg.get("allow_pending", False)
    allow_not_checked = cfg.get("allow_not_checked", False)
    allow_failed = cfg.get("allow_failed", False)

    if checkpoint is None or verification_result is None:
        return False

    struct_check = verification_result.verification_checks.get("structural", {})
    if not struct_check.get("passed", False):
        return False

    status = verification_result.verification_status
    if status == "PASSED":
        return True
    if status == "FAILED":
        return bool(allow_failed)
    if status == "PENDING":
        return bool(allow_pending) and not require_passed
    if status == "NOT_CHECKED":
        return bool(allow_not_checked) and not require_passed
    return False


class CheckpointVerifier:
    """Deterministic validation & eligibility module for Phase 1 and Phase 5."""

    def __init__(
        self,
        require_non_empty: bool = True,
        max_discrepancy_tolerance: float = 1e-4,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.require_non_empty = require_non_empty
        self.tolerance = max_discrepancy_tolerance
        self.config = config or {}
        self.eligibility_config = self.config.get("eligibility", {})

    def verify(
        self,
        checkpoint: EpisodicCheckpoint,
        benchmark_label: Optional[Any] = None,
    ) -> VerificationResult:
        """Runs all Phase 5 verification checks on an EpisodicCheckpoint.

        Note: benchmark_label is strictly ignored to guarantee zero test-label leakage.
        """
        t0 = time.time()
        if benchmark_label is not None:
            logger.warning("benchmark_label passed to verify() was ignored to prevent test-label leakage.")

        struct_res = check_structural_validity(checkpoint)
        math_res = check_mathematical_expressions(checkpoint, tolerance=self.tolerance)
        det_res = check_deterministic_answers(checkpoint, math_check=math_res, tolerance=self.tolerance)
        cons_res = check_internal_consistency(checkpoint)
        sig_res = collect_supporting_signals(checkpoint)

        checks = {
            "structural": struct_res,
            "mathematical": math_res,
            "deterministic": det_res,
            "internal_consistency": cons_res,
            "supporting_signals": sig_res,
        }

        required_keys = ("structural", "mathematical", "deterministic", "internal_consistency")
        statuses = [checks[k]["status"] for k in required_keys]

        if "FAILED" in statuses:
            final_status = "FAILED"
        elif "PENDING" in statuses:
            final_status = "PENDING"
        elif all(s == "PASSED" for s in statuses):
            final_status = "PASSED"
        else:
            final_status = "PENDING"

        # Heuristic confidence = fraction of required checks that PASSED (NOT calibrated probability)
        passed_req = sum(1 for s in statuses if s == "PASSED")
        heuristic_conf = round(passed_req / len(required_keys), 4)

        reasons: List[str] = []
        for k in required_keys:
            reasons.extend(f"{k}:{r}" for r in checks[k].get("reasons", []))

        duration_ms = round((time.time() - t0) * 1000.0, 3)

        result = VerificationResult(
            checkpoint_id=getattr(checkpoint, "checkpoint_id", "unknown"),
            problem_id=str(getattr(checkpoint, "problem_id", "unknown")),
            verification_status=final_status,
            verification_reasons=reasons,
            verification_checks=checks,
            verification_confidence=heuristic_conf,
            eligible_for_recovery=False,
            duration_ms=duration_ms,
            missing_signals=list(sig_res.get("missing_signals", [])),
        )
        result.eligible_for_recovery = is_checkpoint_eligible(
            checkpoint, result, eligibility_config=self.eligibility_config
        )

        logger.info(
            "Verified checkpoint | problem=%s id=%s status=%s eligible=%s duration_ms=%.3f missing=%s",
            result.problem_id,
            result.checkpoint_id,
            result.verification_status,
            result.eligible_for_recovery,
            result.duration_ms,
            result.missing_signals,
        )
        return result

    def is_eligible(
        self,
        checkpoint: EpisodicCheckpoint,
        verification_result: VerificationResult,
    ) -> bool:
        """Public eligibility API for Phase 6 recovery controller."""
        return is_checkpoint_eligible(checkpoint, verification_result, self.eligibility_config)

    def verify_and_attach(self, checkpoint: EpisodicCheckpoint) -> VerificationResult:
        """Verifies a checkpoint and attaches the updated Phase 5 metadata to it."""
        res = self.verify(checkpoint)
        checkpoint.verification_status = res.verification_status
        checkpoint.verification_passed = res.verification_status == "PASSED"
        checkpoint.eligible_for_recovery = res.eligible_for_recovery
        checkpoint.verification_result = res.to_dict()
        return res

    # -----------------------------------------------------------------------
    # Backward-compatible Phase 1 turn-level verification API
    # -----------------------------------------------------------------------
    def verify_turn(
        self,
        output_text: str,
        turn_index: int,
        extracted_answer: Optional[str] = None,
        equations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Performs multi-criteria deterministic verification on a turn's output (Phase 1 API)."""
        flags = {
            "non_empty": False,
            "balanced_delimiters": False,
            "arithmetic_valid": True,
            "no_obvious_contradiction": True,
            "format_valid": True,
        }

        stripped = (output_text or "").strip()
        if stripped and len(stripped) > 5 and stripped not in ["[]", "{}", "None", "[FINISH]"]:
            flags["non_empty"] = True

        flags["balanced_delimiters"] = self._check_balanced_delimiters(output_text or "")

        eq_results = []
        if equations:
            for eq in equations:
                valid, reason = self._verify_simple_equation(eq)
                eq_results.append((eq, valid, reason))
                if not valid:
                    flags["arithmetic_valid"] = False

        if re.search(r"[a-zA-Z]\^2\s*=\s*-\d+", output_text or ""):
            low = (output_text or "").lower()
            if "contradiction" not in low and "no real" not in low and "extraneous" not in low:
                flags["no_obvious_contradiction"] = False

        passed_count = sum(1 for v in flags.values() if v)
        total_checks = len(flags)
        verification_passed = (
            flags["non_empty"]
            and flags["balanced_delimiters"]
            and flags["arithmetic_valid"]
            and flags["no_obvious_contradiction"]
        )

        return {
            "verification_passed": verification_passed,
            "confidence_estimate": float(passed_count / total_checks),
            "is_rollback_eligible": verification_passed and flags["non_empty"],
            "flags": flags,
            "equation_checks": eq_results,
        }

    def _check_balanced_delimiters(self, text: str) -> bool:
        stack = []
        pairs = {")": "(", "]": "[", "}": "{"}
        for char in text:
            if char in "([{":
                stack.append(char)
            elif char in ")]}":
                if not stack or stack[-1] != pairs[char]:
                    return False
                stack.pop()
        return len(stack) == 0

    def _verify_simple_equation(self, eq_str: str) -> Tuple[bool, str]:
        parts = eq_str.split("=")
        if len(parts) != 2:
            return True, "not_binary_equality"
        lhs_ok, lhs_val, lhs_reason = safe_eval_arithmetic(parts[0])
        rhs_ok, rhs_val, rhs_reason = safe_eval_arithmetic(parts[1])
        if not lhs_ok or not rhs_ok:
            return True, "parse_skip"
        if lhs_val is None or rhs_val is None:
            return True, "algebraic_or_symbolic"
        if math.isclose(lhs_val, rhs_val, rel_tol=self.tolerance, abs_tol=self.tolerance):
            return True, "valid_arithmetic"
        return False, f"mismatch: {lhs_val} != {rhs_val}"
