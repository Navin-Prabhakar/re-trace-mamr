"""Main Deliberation Runner implementing Algorithm 1 (ReTrace-MAMR) and baseline ablation modes."""

from typing import Dict, Any, List, Optional
import uuid
import logging
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.memory.verifier import CheckpointVerifier
from retrace_mamr.memory.buffer import CheckpointBuffer
from retrace_mamr.memory.replay import SelectiveReplayEngine
from retrace_mamr.recovery.features import RecoveryFeatureExtractor
from retrace_mamr.recovery.heuristic import HeuristicRecoveryController
from retrace_mamr.recovery.policy import LearnedRecoveryPolicy
from retrace_mamr.causal.influence import CausalInfluenceEngine
from retrace_mamr.eval.math_eval import MathEvaluator

logger = logging.getLogger(__name__)


class DeliberationRunner:
    """Orchestrates multi-turn deliberation across ReMA, Dr. MAMR, and ReTrace-MAMR."""

    def __init__(
        self,
        meta_agent: MetaThinkingAgent,
        reasoning_agent: ReasoningAgent,
        mode: str = "retrace",           # "rema", "dr_mamr", or "retrace"
        max_turns: int = 6,
        token_budget: int = 4096,
        checkpoint_window_k: int = 3,
        controller_type: str = "heuristic",
        learned_policy: Optional[LearnedRecoveryPolicy] = None,
    ):
        self.meta_agent = meta_agent
        self.reasoning_agent = reasoning_agent
        self.mode = mode.lower()
        self.max_turns = max_turns
        self.token_budget = token_budget

        self.verifier = CheckpointVerifier()
        self.buffer = CheckpointBuffer(max_size=checkpoint_window_k)
        self.replay_engine = SelectiveReplayEngine(token_budget=token_budget)
        self.feature_extractor = RecoveryFeatureExtractor()
        self.heuristic_controller = HeuristicRecoveryController()
        self.learned_policy = learned_policy
        self.controller_type = controller_type
        self.causal_engine = CausalInfluenceEngine()

    def run_problem(self, problem: str, ground_truth: Optional[str] = None) -> Dict[str, Any]:
        """Executes full multi-turn deliberation on a single problem instance."""
        self.buffer.clear()
        trajectory: List[Dict[str, Any]] = []
        actions_taken: List[str] = []

        total_tokens_generated = 0
        total_tokens_discarded = 0
        active_context = ""
        last_candidate_answer = None

        meta_history: List[Dict[str, str]] = []
        reasoner_history: List[Dict[str, str]] = []

        for turn in range(1, self.max_turns + 1):
            # Step 1: Meta-Thinking Agent generates directive m_t
            compact_progress = self.buffer.format_compact_progress() if self.mode == "retrace" else ""
            meta_res = self.meta_agent.plan_next_step(
                problem=problem,
                compact_progress=compact_progress,
                conversation_history=meta_history,
            )
            meta_directive = meta_res["thought"]
            meta_history.append({"role": "assistant", "content": meta_directive})

            # Check if meta signaled FINISH and reasoner already has an answer
            if meta_res["is_finish"] and last_candidate_answer is not None:
                actions_taken.append("FINISH")
                break

            # Step 2: Reasoning Agent executes reasoning step y_t
            reason_res = self.reasoning_agent.reason_step(
                problem=problem,
                meta_instruction=meta_directive,
                active_context=active_context,
                conversation_history=reasoner_history,
            )
            reason_output = reason_res["output"]
            turn_tokens = reason_res["token_count"]
            total_tokens_generated += turn_tokens

            if reason_res["extracted_answer"]:
                last_candidate_answer = reason_res["extracted_answer"]

            # Step 3: Verification & deterministic checks
            v_res = self.verifier.verify_turn(
                output_text=reason_output,
                turn_index=turn,
                extracted_answer=reason_res["extracted_answer"],
                equations=reason_res["equations"],
            )

            # Step 4: Checkpoint recording (ReTrace mode)
            checkpoint = None
            if self.mode == "retrace":
                cp_id = f"cp_turn_{turn}_{str(uuid.uuid4())[:6]}"
                checkpoint = EpisodicCheckpoint(
                    checkpoint_id=cp_id,
                    turn_index=turn,
                    agent_role="reasoner",
                    raw_content=reason_output,
                    compact_summary=reason_output[:120].strip() + ("..." if len(reason_output) > 120 else ""),
                    extracted_answer=reason_res["extracted_answer"],
                    equations=reason_res["equations"],
                    confidence=v_res["confidence_estimate"],
                    causal_influence=0.2,  # Baseline prior
                    verification_passed=v_res["verification_passed"],
                    disagreement_score=0.0,
                    token_count=turn_tokens,
                    token_offset=total_tokens_generated,
                )
                if v_res["is_rollback_eligible"]:
                    self.buffer.append(checkpoint)

            # Step 5: Determine recovery action
            features_dict = {}
            if self.mode == "single":
                # Single-agent direct baseline: terminates in turn 1
                action = "FINISH"

            elif self.mode == "rema":
                # Baseline ReMA: strictly linear, no recovery
                action = "FINISH" if meta_res["is_finish"] else "CONTINUE"

            elif self.mode == "dr_mamr":
                # Baseline Dr. MAMR: binary full restart or continue
                if reason_res["is_restart"]:
                    action = "FULL_RESTART"
                elif meta_res["is_finish"]:
                    action = "FINISH"
                else:
                    action = "CONTINUE"

            elif self.mode == "always_restart":
                # Naive recovery: always wipes entire context on error
                if reason_res["is_restart"] or not v_res["verification_passed"]:
                    action = "FULL_RESTART"
                elif meta_res["is_finish"]:
                    action = "FINISH"
                else:
                    action = "CONTINUE"

            elif self.mode == "always_rollback_1":
                # Fixed rollback-1: always rewinds exactly 1 turn
                if reason_res["is_restart"] or not v_res["verification_passed"]:
                    action = "ROLLBACK_1" if len(self.buffer) >= 1 else "FULL_RESTART"
                elif meta_res["is_finish"]:
                    action = "FINISH"
                else:
                    action = "CONTINUE"

            else:
                # Proposed ReTrace-MAMR: selective recovery action space
                features = self.feature_extractor.extract_features(
                    buffer=self.buffer,
                    current_output={**reason_res, **v_res},
                    current_turn=turn,
                    max_turns=self.max_turns,
                    current_token_count=total_tokens_generated,
                    token_budget=self.token_budget,
                    meta_directive=meta_directive,
                )
                features_dict = features

                if self.controller_type == "learned" and self.learned_policy:
                    action = self.learned_policy.predict_action(features)
                else:
                    action = self.heuristic_controller.select_action(
                        features=features,
                        buffer=self.buffer,
                        raw_output={**reason_res, **v_res},
                        current_turn=turn,
                    )

            actions_taken.append(action)

            # Step 6: Action execution & state transitions
            if action == "FINISH":
                trajectory.append({
                    "turn": turn,
                    "meta_directive": meta_directive,
                    "reasoner_output": reason_output,
                    "action": action,
                    "verification": v_res,
                    "features": features_dict,
                })
                break

            elif action == "FULL_RESTART":
                # Drops entire previous reasoning history (Dr. MAMR Y_<2t)
                total_tokens_discarded += total_tokens_generated
                active_context = ""
                reasoner_history = []
                meta_history = []
                self.buffer.clear()
                last_candidate_answer = None

            elif action.startswith("ROLLBACK_"):
                # Selective rollback: prune buffer back and reconstruct standardized context
                target_tuple = self.buffer.select_rollback_target(current_turn=turn)
                if target_tuple:
                    target_cp, steps_back, _ = target_tuple
                    discarded_cps = self.buffer.rollback_to(target_cp.checkpoint_id)
                    discarded_tokens = self.replay_engine.calculate_discarded_tokens(
                        discarded_checkpoints=discarded_cps,
                        extra_turn_tokens=turn_tokens,
                    )
                    total_tokens_discarded += discarded_tokens
                    active_context = self.replay_engine.reconstruct_context(
                        problem=problem,
                        target_checkpoint=target_cp,
                        active_checkpoints=self.buffer.checkpoints,
                        latest_meta_directive=meta_directive,
                    )
                    # Reset agent histories to the pruned point
                    reasoner_history = [{"role": "assistant", "content": target_cp.raw_content}]
                    meta_history = [
                        {"role": "assistant", "content": f"Resuming from verified Checkpoint Turn {target_cp.turn_index}"}
                    ]

            elif action == "REVISE_LAST":
                total_tokens_discarded += turn_tokens
                # Request reasoner to revise immediately without changing buffer

            elif action == "CONTINUE":
                active_context += f"\nTurn {turn} output: {reason_output}\n"
                reasoner_history.append({"role": "assistant", "content": reason_output})
                meta_history.append({"role": "user", "content": f"Reasoning output from turn {turn}:\n{reason_output}"})

            trajectory.append({
                "turn": turn,
                "meta_directive": meta_directive,
                "reasoner_output": reason_output,
                "action": action,
                "verification": v_res,
                "features": features_dict,
            })

        # Final answer resolution
        if last_candidate_answer is None and trajectory:
            last_candidate_answer = MathEvaluator.extract_boxed_answer(trajectory[-1]["reasoner_output"])

        is_correct = False
        if ground_truth is not None and last_candidate_answer is not None:
            is_correct = MathEvaluator.is_math_equivalent(last_candidate_answer, ground_truth)

        return {
            "problem": problem,
            "ground_truth": ground_truth,
            "final_answer": last_candidate_answer,
            "is_correct": is_correct,
            "turns_used": len(actions_taken),
            "actions_taken": actions_taken,
            "tokens_generated": total_tokens_generated,
            "tokens_discarded": total_tokens_discarded,
            "trajectory": trajectory,
        }

