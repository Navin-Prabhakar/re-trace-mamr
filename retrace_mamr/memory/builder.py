"""Deterministic Checkpoint Builder for Phase 4 (Observational Episodic Memory).

Constructs compact, serializable EpisodicCheckpoint objects from agent turn outputs
without making unnecessary extra LLM calls or fabricating missing signals.
"""

from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import re
import logging

from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.eval.evaluator import AnswerEvaluator

logger = logging.getLogger("ReTrace-CheckpointBuilder")


class CheckpointBuilder:
    """Builds compact episodic checkpoints from Meta-Thinker and Reasoner outputs."""

    def __init__(
        self,
        summary_max_chars: int = 280,
        max_facts: int = 5,
        max_equations: int = 5,
        use_embedding_disagreement: bool = True,
    ):
        self.summary_max_chars = max(50, int(summary_max_chars))
        self.max_facts = max(1, int(max_facts))
        self.max_equations = max(1, int(max_equations))
        self.use_embedding_disagreement = use_embedding_disagreement
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is None and self.use_embedding_disagreement:
            try:
                from retrace_mamr.causal.embeddings import StepEmbeddingModel
                self._embedder = StepEmbeddingModel(use_hf=False)
            except Exception:
                self._embedder = None
        return self._embedder

    @staticmethod
    def extract_equations_from_text(text: str, max_equations: int = 5) -> List[str]:
        """Deterministically extracts clean binary mathematical equations from reasoning text.

        Handles GSM8K `<<expr=val>>` annotations, strips prose prefixes (`Step 1: ...`),
        preserves LaTeX commands (`\\frac`, `\\text`), and splits chained equalities
        so arithmetic pairs remain verifiable.
        """
        if not text:
            return []

        cleaned: List[str] = []
        seen = set()
        label_exprs: Dict[str, str] = {}

        def _strip_edge_delims(s: str) -> str:
            s = re.sub(r"\s+", " ", s).strip(" .,$")
            # Strip unmatched LaTeX math delimiters \( \) \[ \] without eating \frac / \text
            for delim in (r"\(", r"\)", r"\[", r"\]"):
                if s.startswith(delim):
                    s = s[len(delim):].strip()
                if s.endswith(delim):
                    s = s[:-len(delim)].strip()
            return s.strip(" .,$")

        def _add_candidate(raw_eq: str) -> None:
            eq_clean = _strip_edge_delims(raw_eq)
            if len(eq_clean) >= 3 and any(ch.isdigit() for ch in eq_clean) and eq_clean not in seen:
                seen.add(eq_clean)
                cleaned.append(eq_clean)

        # 1. Prefer explicit GSM8K inline calculation tags <<expr=val>> when present
        for inner in re.findall(r"<<([^<>]+=[^<>]+)>>", text):
            _add_candidate(inner)
        if cleaned:
            return cleaned[-max_equations:]

        # 2. Split on newlines or sentence terminators (preserving decimal points like 3.5)
        clauses = re.split(r"[\n;!?]+|\.(?=\s|$)", text)
        for clause in clauses:
            # Strip prose labels before ':' (e.g. "- Total cost: 500 + 800 = 1300")
            if ":" in clause:
                clause = clause.split(":")[-1]
            # If clause contains inline math \( ... \), prefer the math span
            math_spans = re.findall(r"\\\((.*?)\\\)", clause)
            sub_clauses = math_spans if math_spans else [clause]
            for sub in sub_clauses:
                for eq in re.findall(r"([^=]+(?:=[^=]+)+)", sub):
                    parts = [_strip_edge_delims(p) for p in eq.split("=")]
                    if len(parts) == 2:
                        lhs, rhs = parts
                        if any(ch.isdigit() for ch in lhs) and any(ch.isdigit() for ch in rhs):
                            _add_candidate(f"{lhs} = {rhs}")
                        elif not any(ch.isdigit() for ch in lhs) and any(ch.isdigit() for ch in rhs):
                            # Track repeated label assignments like "\text{Books} = 300/15" then "\text{Books} = 20"
                            label_key = re.sub(r"\s+", " ", lhs).lower()
                            if label_key in label_exprs and label_exprs[label_key] != rhs:
                                _add_candidate(f"{label_exprs[label_key]} = {rhs}")
                            else:
                                label_exprs[label_key] = rhs
                        elif any(ch.isdigit() for ch in lhs) or any(ch.isdigit() for ch in rhs):
                            if re.fullmatch(r"[\-\+\*\^/\(\)\w\s\\\{\}]+", lhs) and re.fullmatch(r"[\-\+\*\^/\(\)\w\s\\\{\}\.]+", rhs):
                                _add_candidate(f"{lhs} = {rhs}")
                    elif len(parts) > 2:
                        # Split chained equalities into adjacent pairs, preferring numeric pairs
                        for i in range(len(parts) - 1):
                            lhs, rhs = parts[i], parts[i + 1]
                            if any(ch.isdigit() for ch in lhs) and any(ch.isdigit() for ch in rhs):
                                _add_candidate(f"{lhs} = {rhs}")

        return cleaned[-max_equations:] if max_equations > 0 else cleaned

    def extract_equations(self, text: str) -> List[str]:
        """Deterministically extracts mathematical equations from reasoning text."""
        return self.extract_equations_from_text(text, max_equations=self.max_equations)

    def extract_key_facts(self, text: str) -> List[str]:
        """Deterministically extracts concise factual statements or intermediate conclusions."""
        if not text:
            return []
        lines = [ln.strip(" -*•\t") for ln in re.split(r"[\n]+", text) if ln.strip()]
        facts: List[str] = []
        for ln in lines:
            # Skip markdown headings or very short fragments
            if ln.startswith("#") or len(ln) < 12:
                continue
            # Prefer lines containing numbers, conclusions, or key steps
            if any(ch.isdigit() for ch in ln) or any(
                kw in ln.lower() for kw in ("therefore", "thus", "total", "gives", "equals", "step")
            ):
                compact_ln = re.sub(r"\s+", " ", ln)
                if len(compact_ln) > 140:
                    compact_ln = compact_ln[:137] + "..."
                facts.append(compact_ln)
                if len(facts) >= self.max_facts:
                    break

        if not facts and lines:
            for ln in lines[: self.max_facts]:
                compact_ln = re.sub(r"\s+", " ", ln)
                facts.append(compact_ln[:140])
        return facts

    def build_summary(self, reasoner_output: str, meta_output: str = "") -> str:
        """Builds a compact summary string bounded by summary_max_chars."""
        source = (reasoner_output or meta_output or "").strip()
        if not source:
            return ""
        # Strip LaTeX display markers and collapse whitespace
        cleaned = source.replace(r"\[", "").replace(r"\]", "")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) <= self.summary_max_chars:
            return cleaned
        return cleaned[: self.summary_max_chars - 3].rstrip() + "..."

    def compute_disagreement(self, meta_output: str, reasoner_output: str) -> Optional[float]:
        """Computes semantic disagreement in [0, 1] between Meta-Thinker and Reasoner.

        Returns None when either output is missing (never fabricates a score).
        """
        if not meta_output or not reasoner_output:
            return None
        embedder = self._get_embedder()
        if embedder is None:
            return None
        try:
            vec_meta = embedder.embed_text(meta_output)
            vec_reasoner = embedder.embed_text(reasoner_output)
            sim = embedder.cosine_similarity(vec_meta, vec_reasoner)
            # Cosine similarity in [-1, 1] -> disagreement in [0, 1]
            disagreement = max(0.0, min(1.0, 1.0 - max(0.0, sim)))
            return round(float(disagreement), 4)
        except Exception:
            return None

    def build_checkpoint(
        self,
        problem_id: Any,
        turn_id: int,
        agent_role: str,
        reasoner_output: str,
        meta_output: str = "",
        token_count: int = 0,
        token_position: int = 0,
        confidence: Optional[float] = None,
        confidence_source: str = "unavailable",
        causal_influence: Optional[float] = None,
        causal_source: str = "unavailable",
        equations: Optional[List[str]] = None,
        answer_belief: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> EpisodicCheckpoint:
        """Creates a structured, serializable EpisodicCheckpoint from a reasoning turn."""
        pid_str = str(problem_id)
        checkpoint_id = f"p{pid_str}_t{turn_id}_{agent_role}"

        extracted_ans = answer_belief if answer_belief is not None else AnswerEvaluator.extract_answer(reasoner_output)
        eq_list = list(equations[-self.max_equations:]) if equations else self.extract_equations(reasoner_output)
        facts = self.extract_key_facts(reasoner_output)
        summary = self.build_summary(reasoner_output, meta_output)
        disagreement = self.compute_disagreement(meta_output, reasoner_output)

        meta = {
            "confidence_source": confidence_source if confidence is not None else "unavailable",
            "causal_influence_source": causal_source if causal_influence is not None else "unavailable",
            "disagreement_available": disagreement is not None,
            "summary_char_len": len(summary),
            "num_facts": len(facts),
            "num_equations": len(eq_list),
        }
        if extra_metadata:
            meta.update(extra_metadata)

        cp = EpisodicCheckpoint(
            checkpoint_id=checkpoint_id,
            turn_index=int(turn_id),
            agent_role=str(agent_role),
            raw_content=reasoner_output or "",
            compact_summary=summary,
            extracted_answer=extracted_ans,
            equations=eq_list,
            confidence=confidence,
            causal_influence=causal_influence,
            verification_passed=True,
            disagreement_score=disagreement,
            token_count=int(token_count),
            token_offset=int(token_position),
            metadata=meta,
            problem_id=pid_str,
            key_facts=facts,
            verification_status="NOT_CHECKED",
            created_at=datetime.now(timezone.utc).isoformat(),
            schema_version="1.0",
        )

        logger.info(
            "Checkpoint created | problem=%s turn=%s id=%s role=%s facts=%d eqs=%d status=%s causal_avail=%s conf_avail=%s",
            cp.problem_id,
            cp.turn_index,
            cp.checkpoint_id,
            cp.agent_role,
            len(cp.key_facts),
            len(cp.equations),
            cp.verification_status,
            cp.causal_influence is not None,
            cp.confidence is not None,
        )
        return cp
