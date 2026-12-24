"""Reasoning Agent implementation following Dr. MAMR (ICLR 2026) and ReTrace-MAMR."""

from typing import List, Dict, Optional, Any
import re
from retrace_mamr.agents.llm_client import LLMClient


REASONER_SYSTEM_PROMPT = """Please reason step by step. When asked to finalize your answer, place your result within \\boxed{}.

Deliberation Instruction
If your previous reasoning is based on assumptions that are contradicted or made incomplete by new instructions, you must explicitly output:
<restart>
Reason: <One-sentence justification>

Rethinking Rules for New Information
1. Upon receiving new information, re-evaluate all prior assumptions, steps, and conclusions.
2. If the new information invalidates or alters your earlier reasoning, clearly acknowledge this and issue a <restart>.
3. Do not simply add new information to prior reasoning — verify that the existing logic still holds.
4. Ask clarifying questions only if essential information is missing and further reasoning is blocked.
5. If you revise your reasoning due to new information, explicitly state:
"Given this new information, I need to revise my approach."
"""


class ReasoningAgent:
    """Low-level solver agent (pi_l) executing algebraic derivations and proofs."""

    def __init__(self, llm_client: LLMClient, system_prompt: Optional[str] = None):
        self.client = llm_client
        self.system_prompt = system_prompt or REASONER_SYSTEM_PROMPT

    def reason_step(
        self,
        problem: str,
        meta_instruction: str,
        active_context: str = "",
        conversation_history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Executes a reasoning turn given the problem and the current meta-directive."""
        user_prompt = f"Problem: {problem}\n"
        if active_context:
            user_prompt += f"\nActive Working Context:\n{active_context}\n"
        user_prompt += f"\nMeta-Planner Directive:\n{meta_instruction}\n\nExecute your reasoning step:"

        gen_kwargs: Dict[str, Any] = {
            "system_prompt": self.system_prompt,
            "user_prompt": user_prompt,
            "history": conversation_history or [],
        }
        if max_new_tokens_override is not None:
            gen_kwargs["max_new_tokens_override"] = max_new_tokens_override
        response = self.client.generate(**gen_kwargs)

        # Detect restart / deliberation signals
        is_restart = "<restart>" in response
        is_rollback = "<rollback>" in response

        # Extract answer: prioritize AnswerEvaluator (GSM8K ####, \boxed{}, Final Answer:)
        extracted_answer = None
        try:
            from retrace_mamr.eval.evaluator import AnswerEvaluator
            extracted_answer = AnswerEvaluator.extract_answer(response)
        except Exception:
            pass

        if not extracted_answer:
            boxed_match = re.search(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", response)
            extracted_answer = boxed_match.group(1).strip() if boxed_match else None

        # Extract clean equations using shared CheckpointBuilder helper
        from retrace_mamr.memory.builder import CheckpointBuilder
        cleaned_eqs = CheckpointBuilder.extract_equations_from_text(response, max_equations=8)

        # Token count from client metadata or approximation
        client_meta = getattr(self.client, "last_metadata", {})
        token_count = client_meta.get("tokens_generated", max(1, int(len(response.split()) * 1.3)))
        latency_s = client_meta.get("latency_s", 0.0)

        return {
            "output": response,
            "is_restart": is_restart,
            "is_rollback": is_rollback,
            "extracted_answer": extracted_answer,
            "equations": cleaned_eqs,
            "token_count": token_count,
            "latency_s": latency_s,
            "metadata": client_meta,
            "raw_text": response,
        }

