"""Meta-Thinking Agent implementation following Dr. MAMR (ICLR 2026)."""

from typing import List, Dict, Optional, Any
import re
from retrace_mamr.agents.llm_client import LLMClient


META_THINKER_SYSTEM_PROMPT = """You are a meta-think agent that represents human high-level think process. When solving a question, you will have a discussion with the human, and each time you will think about what to do next. For example:
• Exploring multiple angles and approaches
• Breaking down the solution into clear steps
• Continuously reflecting on intermediate results honestly and adapting your strategy as you progress
• Backtracking when necessary
• Requesting exploration of multiple solutions individually
• Finally, confirm the answer with the tag [FINISH].
Please do not focus on completing the task by calculating the final answer; that step will be handled by a separate reasoning agent."""


class MetaThinkingAgent:
    """High-level planner agent (pi_h) responsible for task decomposition, subgoal setting, and steering."""

    def __init__(self, llm_client: LLMClient, system_prompt: Optional[str] = None):
        self.client = llm_client
        self.system_prompt = system_prompt or META_THINKER_SYSTEM_PROMPT

    def plan_next_step(
        self,
        problem: str,
        compact_progress: str = "",
        conversation_history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Proposes the next directive (m_t) or signals completion."""
        user_prompt = f"Problem: {problem}\n"
        if compact_progress:
            user_prompt += f"\nVerified Progress Checkpoints:\n{compact_progress}\n"
        user_prompt += "\nWhat is the next directive or step for the reasoning agent? If the problem is fully and correctly solved, confirm with [FINISH]."

        gen_kwargs: Dict[str, Any] = {
            "system_prompt": self.system_prompt,
            "user_prompt": user_prompt,
            "history": conversation_history or [],
        }
        if max_new_tokens_override is not None:
            gen_kwargs["max_new_tokens_override"] = max_new_tokens_override
        response = self.client.generate(**gen_kwargs)

        is_finish = "[FINISH]" in response or "[finish]" in response.lower()
        meta = getattr(self.client, "last_metadata", {})
        return {
            "thought": response,
            "is_finish": is_finish,
            "raw_text": response,
            "latency_s": meta.get("latency_s", 0.0),
            "tokens": meta.get("tokens_generated", max(1, int(len(response.split()) * 1.3))),
            "metadata": meta,
        }
