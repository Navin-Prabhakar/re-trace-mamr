"""Answer extraction, normalization, and evaluation module for ReTrace-MAMR (Phase 2).

Provides deterministic and symbolic checking across GSM8K, MATH, and standard LLM formats.
"""

from typing import Optional, Union, Dict, Any, List
import re
import math
import logging

from retrace_mamr.eval.math_eval import safe_eval_numeric

logger = logging.getLogger("ReTrace-Evaluator")


class AnswerEvaluator:
    """Comprehensive answer extractor and mathematical equivalence evaluator."""

    # Explicit marker patterns in order of precedence
    # 1. GSM8K hash marker
    # 2. LaTeX boxed marker
    # 3. Explicit "Final Answer: <ans>" or "Final answer is <ans>"
    # 4. Explicit "The answer is <ans>" or "Answer: <ans>"
    # 5. Fallback sentence-level conclusion
    PATTERNS = [
        # GSM8K delimiter (e.g. "#### 180" or "#### -7")
        r"####\s*([^\n\r]+)",
        # LaTeX \boxed{...} with potential whitespace
        r"\\boxed\{([^{}]+)\}",
        # Explicit Final Answer: or Final Answer is
        r"(?:final\s+answer)\s*(?::|is)\s*([$]?\s*[-+]?[0-9\.,/\*\+\^\\a-zA-Z\{\}\(\)]+[$]?)",
        # The answer is: or The answer is
        r"(?:the\s+answer\s+is|answer\s*:)\s*([$]?\s*[-+]?[0-9\.,/\*\+\^\\a-zA-Z\{\}\(\)]+[$]?)",
    ]

    @classmethod
    def extract_answer(cls, text: Optional[str]) -> Optional[str]:
        """Extracts the final answer from reasoning text using strict marker precedence.
        
        Avoids picking intermediate reasoning numbers by strictly checking markers first.
        
        Args:
            text: Raw generated response or reference string.
            
        Returns:
            Extracted answer candidate string or None if unparseable.
        """
        if not text or not str(text).strip():
            return None

        clean_text = str(text).strip()

        # 1. Check for GSM8K '####' marker first (often at the end)
        if "####" in clean_text:
            parts = clean_text.split("####")
            candidate = parts[-1].strip()
            # If candidate spans multiple lines, take the first line
            candidate = candidate.splitlines()[0].strip()
            if candidate:
                return cls.clean_candidate(candidate)

        # 2. Check for nested LaTeX \boxed{...}
        boxed_idx = clean_text.rfind(r"\boxed{")
        if boxed_idx != -1:
            depth = 0
            start = boxed_idx + len(r"\boxed{")
            for i in range(start, len(clean_text)):
                if clean_text[i] == "{":
                    depth += 1
                elif clean_text[i] == "}":
                    if depth == 0:
                        candidate = clean_text[start:i].strip()
                        return cls.clean_candidate(candidate)
                    depth -= 1

        # 3. Regex matching in order of specificity
        for pattern in cls.PATTERNS:
            matches = re.findall(pattern, clean_text, re.IGNORECASE)
            if matches:
                # Return the last occurrence of the marker
                candidate = matches[-1].strip()
                cleaned = cls.clean_candidate(candidate)
                if cleaned:
                    return cleaned

        # 4. Check if text itself is just a clean answer (e.g. "180" or "-7.5" or "1,500")
        direct_match = re.fullmatch(r"[$]?\s*[-+]?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?[$]?", clean_text)
        if direct_match:
            return cls.clean_candidate(clean_text)

        # 5. Conservative fallback: Look at the final sentence for a terminal standalone number
        sentences = re.split(r"[\n\.]+", clean_text)
        for sent in reversed(sentences):
            sent = sent.strip()
            if not sent:
                continue
            terminal_num = re.search(r"[-+]?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?\b", sent)
            if terminal_num and ("answer" in sent.lower() or "result" in sent.lower() or "equal" in sent.lower()):
                return cls.clean_candidate(terminal_num.group(0))

        return None

    @classmethod
    def clean_candidate(cls, s: str) -> str:
        """Removes enclosing wrappers, trailing periods, quotes, and dollar signs."""
        if not s:
            return ""
        c = s.strip()
        # Remove markdown bold/italics
        c = c.strip("*_`~")
        # Remove enclosing dollar signs and escaped currency markers
        c = c.replace(r"\$", "")
        c = re.sub(r"^\$+|\$+$", "", c).strip()
        # Remove trailing sentence punctuation
        c = c.rstrip(".:;,! ")
        # Convert unicode minus sign to standard hyphen
        c = c.replace("−", "-")
        return c.strip()

    _LATEX_TEXT_CMD_RE = re.compile(r"\\(?:text|mathrm|textbf|mbox|mathit|operatorname)\{([^{}]*)\}")
    _LATEX_SPACING_RE = re.compile(r"\\(?:,|;|!|quad|qquad|\s)")
    _TRAILING_UNIT_RE = re.compile(
        r"^([-+]?(?:\d+(?:\.\d+)?|\(\d+(?:\.\d+)?\)/\(\d+(?:\.\d+)?\)|\d+/\d+))([a-zA-Z]{2,})$"
    )
    _NON_UNIT_SUFFIXES = frozenset({"pi", "inf", "nan", "sqrt", "sin", "cos", "tan", "log", "ln", "exp"})

    @classmethod
    def normalize_answer(cls, ans: Optional[str]) -> str:
        r"""Normalizes an answer string for standardized comparison.
        
        Handles:
        - Commas in large numbers (1,500 -> 1500)
        - Trailing zeros in decimals (180.00 -> 180)
        - Negative signs
        - Whitespace removal
        - Basic LaTeX expressions (\frac, \sqrt, \text, spacing) and trailing units
        """
        if ans is None:
            return ""

        s = cls.clean_candidate(str(ans))
        if not s:
            return ""

        # Unwrap LaTeX text/font wrappers cleanly (remove both command and closing brace)
        for _ in range(2):
            s = cls._LATEX_TEXT_CMD_RE.sub(r"\1", s)

        # Remove LaTeX spacing commands and sizing directives
        s = cls._LATEX_SPACING_RE.sub("", s)
        s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\%", "%")
        s = s.replace("{,}", ",")

        # Remove inner whitespace
        s = re.sub(r"\s+", "", s)

        # Remove thousand-separator commas in numeric expressions (e.g., 1,500 -> 1500)
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)

        # Normalize LaTeX math constructs
        s = s.replace(r"\times", "*").replace(r"\cdot", "*")
        s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)

        # Strip trailing unit words attached to numeric answers (e.g., "5hours" -> "5")
        unit_match = cls._TRAILING_UNIT_RE.fullmatch(s)
        if unit_match and unit_match.group(2).lower() not in cls._NON_UNIT_SUFFIXES:
            s = unit_match.group(1)

        # Simplify numerical floats like 180.0 to integer 180
        try:
            val = float(s)
            if math.isfinite(val) and val.is_integer():
                return str(int(val))
            # Format float without trailing decimal zeros
            if math.isfinite(val):
                formatted = f"{val:.6f}".rstrip("0").rstrip(".")
                return formatted
        except (ValueError, TypeError, OverflowError):
            pass

        return s

    @classmethod
    def is_correct(
        cls,
        predicted: Optional[str],
        reference: Optional[str],
        tolerance: float = 1e-4,
    ) -> bool:
        """Determines whether a predicted response matches the reference answer.
        
        Args:
            predicted: Raw generated response or already extracted answer.
            reference: Reference answer string (e.g. from dataset).
            tolerance: Numerical tolerance for floating-point comparison.
            
        Returns:
            True if predicted answer is mathematically equivalent to reference.
        """
        if predicted is None or reference is None:
            return False

        # Extract candidates if text contains reasoning
        pred_cand = cls.extract_answer(str(predicted)) or str(predicted).strip()
        ref_cand = cls.extract_answer(str(reference)) or str(reference).strip()

        # Normalize both
        pred_norm = cls.normalize_answer(pred_cand)
        ref_norm = cls.normalize_answer(ref_cand)

        if not pred_norm or not ref_norm:
            return False

        # 1. Exact string match (case-insensitive)
        if pred_norm.lower() == ref_norm.lower():
            return True

        # 2. Numerical evaluation comparison using restricted AST parser
        p_val = safe_eval_numeric(pred_norm)
        r_val = safe_eval_numeric(ref_norm)
        if p_val is not None and r_val is not None:
            if math.isclose(p_val, r_val, rel_tol=tolerance, abs_tol=tolerance):
                return True

        # 3. Direct float parsing comparison
        try:
            p_num = float(pred_norm)
            r_num = float(ref_norm)
            if math.isclose(p_num, r_num, rel_tol=tolerance, abs_tol=tolerance):
                return True
        except (ValueError, TypeError):
            pass

        # 4. Symbolic equivalence using SymPy if available
        try:
            import sympy
            p_sym = sympy.sympify(pred_norm)
            r_sym = sympy.sympify(ref_norm)
            diff = sympy.simplify(p_sym - r_sym)
            if diff == 0:
                return True
        except Exception:
            pass

        return False

    @classmethod
    def evaluate_pair(
        cls,
        prediction: Optional[str],
        reference: Optional[str],
        tolerance: float = 1e-4,
    ) -> Dict[str, Any]:
        """Evaluates a single prediction against its reference, returning detailed metadata."""
        extracted_pred = cls.extract_answer(str(prediction)) if prediction else None
        extracted_ref = cls.extract_answer(str(reference)) if reference else None
        
        correct = cls.is_correct(prediction, reference, tolerance=tolerance)

        return {
            "prediction_raw": prediction,
            "extracted_prediction": extracted_pred,
            "normalized_prediction": cls.normalize_answer(extracted_pred),
            "reference_raw": reference,
            "extracted_reference": extracted_ref,
            "normalized_reference": cls.normalize_answer(extracted_ref),
            "is_correct": correct,
        }
