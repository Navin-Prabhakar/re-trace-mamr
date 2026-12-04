"""Mathematical Benchmark Evaluation and Normalization Utilities."""

from typing import Optional, Union, Tuple
import re
import math


class MathEvaluator:
    """Robust LaTeX answer extraction and mathematical equivalence checker."""

    @staticmethod
    def extract_boxed_answer(text: str) -> Optional[str]:
        """Extracts the innermost or primary content within \\boxed{...}."""
        if not text:
            return None

        # Look for \boxed{...}
        idx = text.rfind(r"\boxed{")
        if idx != -1:
            depth = 0
            start = idx + len(r"\boxed{")
            for i in range(start, len(text)):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    if depth == 0:
                        return text[start:i].strip()
                    depth -= 1

        # Fallback regex for \boxed{...}
        m = re.findall(r"\\boxed\{([^{}]+)\}", text)
        if m:
            return m[-1].strip()

        # Check for explicit 'Answer: <digits/formula>' or 'final answer is <digits/formula>'
        ans_pattern = re.search(r"(?:final\s+)?answer\s*(?:is|\:)\s*([$]?[-+]?[0-9\.\/\*\+\\]+[$]?)", text, re.IGNORECASE)
        if ans_pattern:
            return ans_pattern.group(1).replace("$", "").strip()

        return None

    @classmethod
    def normalize_math_string(cls, expr: str) -> str:
        """Standardizes a mathematical string for fair comparison."""
        if expr is None:
            return ""
        s = expr.strip()
        s = s.replace("$", "").replace(" ", "").replace(",", "")
        s = s.replace(r"\text{", "").replace(r"\mathrm{", "")
        s = s.replace(r"\left", "").replace(r"\right", "")
        s = s.replace(r"\times", "*").replace(r"\cdot", "*")

        # Normalize fractions \frac{a}{b} -> (a)/(b)
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        # Normalize \sqrt{x} -> sqrt(x)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        # Handle implicit multiplication like 4sqrt(3) -> 4*sqrt(3) or 2(3) -> 2*(3)
        s = re.sub(r"(\d)(sqrt|\()", r"\1*\2", s)
        s = re.sub(r"(\))(sqrt|\(|\d)", r"\1*\2", s)
        return s

    @classmethod
    def is_math_equivalent(cls, pred: Optional[str], target: Optional[str]) -> bool:
        """Checks mathematical equivalence between predicted and ground truth answer."""
        if pred is None or target is None:
            return False

        p_norm = cls.normalize_math_string(pred)
        t_norm = cls.normalize_math_string(target)

        # 1. Direct string match
        if p_norm.lower() == t_norm.lower():
            return True

        # 2. Try integer/float numerical evaluation
        try:
            p_val = float(eval(p_norm, {"__builtins__": None, "sqrt": math.sqrt}))
            t_val = float(eval(t_norm, {"__builtins__": None, "sqrt": math.sqrt}))
            if math.isclose(p_val, t_val, rel_tol=1e-4, abs_tol=1e-4):
                return True
        except Exception:
            pass

        # 3. Sympy equivalence if sympy is available
        try:
            import sympy
            p_sym = sympy.sympify(p_norm)
            t_sym = sympy.sympify(t_norm)
            if sympy.simplify(p_sym - t_sym) == 0:
                return True
        except Exception:
            pass

        return False
