"""Two-Agent Reasoning Pipeline for Phase 3 & Phase 4 (Meta-Thinker + Reasoner + Observational Memory).

Implements single-backbone multi-agent deliberation where:
1. Meta-Thinker analyzes the problem, decomposes it, and formulates a strategy.
2. Reasoner executes detailed mathematical calculations guided by the strategy.
3. AnswerEvaluator extracts the final answer and evaluates mathematical correctness.
4. (Phase 4, optional) Observational CheckpointBuilder + bounded CheckpointBuffer + CheckpointStore
   records compact episodic checkpoints without altering base prompts or answers.
"""

from typing import List, Dict, Any, Optional
import os
import time
import logging

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.eval.evaluator import AnswerEvaluator
from retrace_mamr.eval.metrics import compute_evaluation_metrics
from retrace_mamr.causal.influence import CausalInfluenceEngine
from retrace_mamr.memory.builder import CheckpointBuilder
from retrace_mamr.memory.buffer import CheckpointBuffer
from retrace_mamr.memory.storage import CheckpointStore
from retrace_mamr.memory.verifier import CheckpointVerifier, collect_supporting_signals
from retrace_mamr.recovery.features import state_to_features
from retrace_mamr.recovery.heuristic import HeuristicRecoveryController
from retrace_mamr.recovery.policy import RecoveryPolicyExecutor
from retrace_mamr.recovery.rewards import RecoveryRewardCalculator

logger = logging.getLogger("ReTrace-TwoAgentPipeline")


class TwoAgentPipeline:
    """Orchestrates the two-agent reasoning workflow over a single LLM backbone."""

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        backend: str = "mock",
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        device: str = "cpu",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        enable_memory: bool = False,
        memory_k: int = 3,
        memory_storage_dir: Optional[str] = None,
        summary_max_chars: int = 280,
        max_facts: int = 5,
        max_equations: int = 5,
        enable_verification: bool = False,
        verification_config: Optional[Dict[str, Any]] = None,
    ):
        self.client = client or LLMClient(
            backend=backend,
            model_name=model_name,
            device=device,
            temperature=temperature,
            max_tokens=max_tokens,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.meta_thinker = MetaThinkingAgent(self.client)
        self.reasoner = ReasoningAgent(self.client)
        self.causal_engine = CausalInfluenceEngine()

        # Phase 4 observational checkpoint memory (disabled by default for Phase 3 compatibility)
        self.enable_memory = enable_memory
        self.memory_k = memory_k
        self._explicit_storage_dir = memory_storage_dir is not None
        resolved_storage_dir = memory_storage_dir or "results/phase4/checkpoints"
        self.problem_buffers: Dict[str, CheckpointBuffer] = {}
        self.checkpoint_builder: Optional[CheckpointBuilder] = None
        self.checkpoint_store: Optional[CheckpointStore] = None
        # Phase 5 deterministic checkpoint verifier (disabled by default for Phase 3/4 compatibility)
        self.enable_verification = enable_verification
        self.checkpoint_verifier: Optional[CheckpointVerifier] = (
            CheckpointVerifier(config=verification_config) if enable_verification else None
        )

        if self.enable_memory:
            self.checkpoint_builder = CheckpointBuilder(
                summary_max_chars=summary_max_chars,
                max_facts=max_facts,
                max_equations=max_equations,
            )
            self.checkpoint_store = CheckpointStore(storage_dir=resolved_storage_dir)

    def get_problem_buffer(self, problem_id: Any) -> CheckpointBuffer:
        """Returns the isolated CheckpointBuffer for a given problem_id."""
        pid = str(problem_id)
        if pid not in self.problem_buffers:
            self.problem_buffers[pid] = CheckpointBuffer(max_size=self.memory_k, problem_id=pid)
        return self.problem_buffers[pid]

    def solve_problem(
        self,
        question: str,
        question_id: Any = None,
        reference_answer: str = "",
        final_answer: str = "",
        turn_id: int = 1,
        token_position: int = 0,
    ) -> Dict[str, Any]:
        """Executes the two-agent workflow for a single reasoning problem (and optionally logs a checkpoint)."""
        t_start = time.time()
        pid = question_id if question_id is not None else "default"

        # 1. Meta-Thinker Step
        logger.info("Executing Meta-Thinker for question %s...", pid)
        meta_res = self.meta_thinker.plan_next_step(problem=question)
        meta_output = meta_res.get("thought", "")
        meta_latency = meta_res.get("latency_s", 0.0)
        meta_tokens = meta_res.get("tokens", 0)

        # 2. Reasoner Step (receives question + Meta-Thinker context)
        logger.info("Executing Reasoner for question %s...", pid)
        reasoner_res = self.reasoner.reason_step(
            problem=question,
            meta_instruction=meta_output,
        )
        reasoner_output = reasoner_res.get("output", "")
        reasoner_latency = reasoner_res.get("latency_s", 0.0)
        reasoner_tokens = reasoner_res.get("token_count", 0)

        # 3. Final Answer Extraction via Phase 2 AnswerEvaluator
        extracted_answer = AnswerEvaluator.extract_answer(reasoner_output)

        # 4. Correctness Evaluation
        ground_truth = final_answer or reference_answer
        is_correct = False
        if ground_truth:
            is_correct = AnswerEvaluator.is_correct(extracted_answer, ground_truth)

        total_latency = time.time() - t_start
        total_tokens = meta_tokens + reasoner_tokens

        result: Dict[str, Any] = {
            "id": question_id,
            "question": question,
            "reference_answer": reference_answer,
            "final_answer": final_answer,
            "meta_output": meta_output,
            "reasoner_output": reasoner_output,
            "extracted_answer": extracted_answer,
            "is_correct": is_correct,
            "inference_time_s": round(total_latency, 3),
            "meta_latency_s": round(meta_latency, 3),
            "reasoner_latency_s": round(reasoner_latency, 3),
            "total_tokens": total_tokens,
            "meta_tokens": meta_tokens,
            "reasoner_tokens": reasoner_tokens,
        }

        # 5. Phase 4 Observational Checkpoint Creation & Bounded Storage
        if self.enable_memory and self.checkpoint_builder is not None and self.checkpoint_store is not None:
            buf = self.get_problem_buffer(pid)
            cp = self.checkpoint_builder.build_checkpoint(
                problem_id=pid,
                turn_id=turn_id,
                agent_role="reasoner",
                reasoner_output=reasoner_output,
                meta_output=meta_output,
                token_count=total_tokens,
                token_position=token_position + total_tokens,
                answer_belief=extracted_answer,
                equations=reasoner_res.get("equations"),
                extra_metadata={
                    "meta_tokens": meta_tokens,
                    "reasoner_tokens": reasoner_tokens,
                    "inference_time_s": round(total_latency, 3),
                },
            )
            # Phase 5: Deterministic verification & eligibility (no rollback/controller action)
            if self.enable_verification and self.checkpoint_verifier is not None:
                v_res = self.checkpoint_verifier.verify_and_attach(cp)
                audit_path = self.checkpoint_store.save_verification_audit(v_res)
                result["verification"] = v_res.to_dict()
                result["verification_audit_path"] = audit_path

            buf.append(cp)
            cp_path = self.checkpoint_store.save_checkpoint(cp)
            raw_path = self.checkpoint_store.save_raw_turn_log(
                problem_id=pid,
                turn_id=turn_id,
                checkpoint_id=cp.checkpoint_id,
                meta_output=meta_output,
                reasoner_output=reasoner_output,
            )
            result["checkpoint"] = cp.to_dict()
            result["buffer_size"] = len(buf)
            result["checkpoint_path"] = cp_path
            result["raw_log_path"] = raw_path

        return result

    def evaluate_records(
        self,
        records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Evaluates a batch of dataset records through the two-agent pipeline."""
        detailed_results = []
        for idx, rec in enumerate(records, start=1):
            qid = rec.get("id", idx)
            q_text = rec.get("question") or rec.get("problem", "")
            ref_ans = rec.get("reference_answer") or rec.get("answer", "")
            fin_ans = rec.get("final_answer", "")

            res = self.solve_problem(
                question=q_text,
                question_id=qid,
                reference_answer=ref_ans,
                final_answer=fin_ans,
            )
            detailed_results.append(res)

        metrics = compute_evaluation_metrics(detailed_results)

        total_time = sum(r["inference_time_s"] for r in detailed_results)
        total_tokens = sum(r["total_tokens"] for r in detailed_results)
        avg_time_per_q = round(total_time / max(1, len(detailed_results)), 3)
        avg_tokens_per_q = round(total_tokens / max(1, len(detailed_results)), 1)

        metrics["total_inference_time_s"] = round(total_time, 3)
        metrics["avg_inference_time_per_q_s"] = avg_time_per_q
        metrics["total_tokens_generated"] = total_tokens
        metrics["avg_tokens_per_q"] = avg_tokens_per_q
        metrics["model_name"] = self.client.model_name
        metrics["backend"] = self.client.backend
        metrics["device"] = self.client.device
        metrics["memory_enabled"] = self.enable_memory
        if self.enable_memory:
            metrics["memory_k"] = self.memory_k

        return {
            "metrics": metrics,
            "results": detailed_results,
        }

    def solve_problem_with_recovery(
        self,
        question: str,
        question_id: Any = None,
        reference_answer: str = "",
        final_answer: str = "",
        max_turns: int = 4,
        token_budget: int = 4096,
        baseline_mode: str = "heuristic",
        recovery_config: Optional[Dict[str, Any]] = None,
        log_dir: str = "results/phase6",
        learned_controller: Optional[Any] = None,
        disable_verification_ablation: bool = False,
    ) -> Dict[str, Any]:
        """Phase 6 End-to-End Heuristic Recovery Loop over Meta-Thinker + Reasoner."""
        t_start = time.time()
        pid = str(question_id if question_id is not None else "default")
        cfg = recovery_config or {}
        thresh = cfg.get("thresholds", {})
        rb_cfg = cfg.get("rollback", {})
        rev_cfg = cfg.get("revision", {})
        k_window = int(rb_cfg.get("default_window", self.memory_k))

        builder = self.checkpoint_builder or CheckpointBuilder(
            summary_max_chars=280, max_facts=5, max_equations=5
        )
        store = (
            self.checkpoint_store
            if (self.checkpoint_store is not None and self._explicit_storage_dir)
            else CheckpointStore(storage_dir=os.path.join(log_dir, "checkpoints"))
        )
        verifier = self.checkpoint_verifier or CheckpointVerifier()
        buffer = CheckpointBuffer(max_size=k_window, problem_id=pid)

        use_token_cost = bool(cfg.get("use_token_cost", True))
        controller = HeuristicRecoveryController(
            disagreement_threshold=float(thresh.get("disagreement_warning", 0.5)),
            disagreement_high=float(thresh.get("disagreement_high", 0.8)),
            causal_drop_threshold=float(thresh.get("causal_drop_warning", -0.2)),
            max_actions_per_problem=int(cfg.get("max_actions_per_problem", 5)),
            max_consecutive_revisions=int(rev_cfg.get("max_consecutive_revisions", 2)),
            max_restarts=int(cfg.get("max_restarts", 2)),
            default_window=k_window,
            allow_unverified_checkpoints=bool(rb_cfg.get("allow_unverified_checkpoints", False)),
            baseline_mode=baseline_mode,
            use_token_cost=use_token_cost,
        )
        executor = RecoveryPolicyExecutor(controller=controller, max_window_k=k_window, log_dir=log_dir)
        reward_calc = RecoveryRewardCalculator(
            token_budget=token_budget,
            eta_token_penalty=0.05 if use_token_cost else 0.0,
            lambda_token_cost=0.01 if use_token_cost else 0.0,
        )

        active_context = ""
        revision_addon = ""
        total_tokens = 0
        discarded_tokens_total = 0
        consecutive_revisions = 0
        restart_count = 0
        recovery_action_count = 0
        turn_history: List[Dict[str, Any]] = []
        recovery_events: List[Dict[str, Any]] = []
        rollout_steps: List[Dict[str, Any]] = []
        final_extracted_answer: Optional[str] = None
        discarded_span_ids: set = set()
        recent_answers: List[Optional[str]] = []
        last_reasoner_output = ""
        last_meta_output = ""

        for turn_idx in range(1, max_turns + 1):
            remaining_for_meta = token_budget - total_tokens
            if remaining_for_meta <= 0:
                break
            compact_progress = buffer.format_compact_progress() if len(buffer) > 0 else ""
            meta_res = self.meta_thinker.plan_next_step(
                problem=question,
                compact_progress=compact_progress,
                max_new_tokens_override=remaining_for_meta,
            )
            last_meta_output = meta_res.get("thought", "")
            meta_tokens = meta_res.get("tokens", 0)

            meta_directive = last_meta_output
            if revision_addon:
                meta_directive = f"{last_meta_output}\n\n[Revision Instruction]\n{revision_addon}"

            remaining_for_reasoner = token_budget - (total_tokens + meta_tokens)
            if remaining_for_reasoner <= 0:
                total_tokens += meta_tokens
                break
            reasoner_res = self.reasoner.reason_step(
                problem=question,
                meta_instruction=meta_directive,
                active_context=active_context,
                max_new_tokens_override=remaining_for_reasoner,
            )
            last_reasoner_output = reasoner_res.get("output", "")
            reasoner_tokens = reasoner_res.get("token_count", 0)
            turn_tokens = meta_tokens + reasoner_tokens
            total_tokens += turn_tokens

            extracted_ans = AnswerEvaluator.extract_answer(last_reasoner_output)
            recent_answers.append(extracted_ans)
            if extracted_ans:
                final_extracted_answer = extracted_ans

            # Phase 4: Build compact checkpoint
            cp = builder.build_checkpoint(
                problem_id=pid,
                turn_id=turn_idx,
                agent_role="reasoner",
                reasoner_output=last_reasoner_output,
                meta_output=last_meta_output,
                token_count=turn_tokens,
                token_position=total_tokens,
                answer_belief=extracted_ans,
                equations=reasoner_res.get("equations"),
            )

            # Phase 5: Deterministic verification & eligibility (no test-label leakage)
            if disable_verification_ablation:
                # Experimental ablation only: bypass verification eligibility gate.
                cp.verification_status = "PASSED"
                cp.eligible_for_recovery = True
                cp.verification_passed = True
                v_res = verifier.verify_and_attach(cp)
                v_res.verification_status = "PASSED"
                v_res.eligible_for_recovery = True
                cp.verification_status = "PASSED"
                cp.eligible_for_recovery = True
                cp.verification_passed = True
            else:
                v_res = verifier.verify_and_attach(cp)

            # Attach deterministic confidence & Shapley-inspired causal influence signals
            if cp.confidence is None:
                raw_meta_conf = (reasoner_res.get("metadata") or {}).get("confidence")
                if raw_meta_conf is not None:
                    cp.confidence = float(raw_meta_conf)
                    cp.metadata["confidence_source"] = "model_metadata"
                else:
                    cp.confidence = float(v_res.verification_confidence or 0.0)
                    cp.metadata["confidence_source"] = "verifier_check_ratio"

            if cp.causal_influence is None:
                status_score = 1.0 if v_res.verification_status == "PASSED" else (-1.0 if v_res.verification_status == "FAILED" else 0.0)
                disagree_val = cp.disagreement_score if cp.disagreement_score is not None else 0.0
                step_delta = status_score * max(0.1, 1.0 - 0.5 * disagree_val)
                rollout_steps.append({"text": last_reasoner_output, "delta_ell": step_delta, "role": "reasoner"})
                ci_val = self.causal_engine.compute_step_causal_influence(last_reasoner_output, rollout_steps)
                cp.causal_influence = round(float(ci_val), 4)
                cp.metadata["causal_influence_source"] = "shapley_embedding_group"

            # Refresh supporting_signals snapshot on verification result
            sig_snapshot = collect_supporting_signals(cp)
            v_res.verification_checks["supporting_signals"] = sig_snapshot
            v_res.missing_signals = list(sig_snapshot.get("missing_signals", []))
            cp.verification_result = v_res.to_dict()

            store.save_verification_audit(v_res)
            store.save_raw_turn_log(pid, turn_idx, cp.checkpoint_id, last_meta_output, last_reasoner_output)

            # Build Phase 6 state & choose action BEFORE appending failed cp to active buffer
            state = {
                "problem": question,
                "problem_id": pid,
                "trajectory_id": f"traj_{pid}_{baseline_mode}",
                "buffer": buffer,
                "active_context": active_context,
                "meta_directive": last_meta_output,
                "current_turn": turn_idx,
                "max_turns": max_turns,
                "current_token_count": total_tokens,
                "token_budget": token_budget,
                "latest_turn_tokens": turn_tokens,
                "latest_turn_id": cp.checkpoint_id,
                "current_checkpoint": cp,
                "discarded_span_ids": discarded_span_ids,
                "latest_turn_latency": round(meta_res.get("latency_s", 0.0) + reasoner_res.get("latency_s", 0.0), 3),
                "consecutive_revisions": consecutive_revisions,
                "restart_count": restart_count,
                "recovery_action_count": recovery_action_count,
                "verification_result": v_res.to_dict(),
                "current_output": {
                    "output": last_reasoner_output,
                    "extracted_answer": extracted_ans,
                    "is_restart": reasoner_res.get("is_restart", False),
                    "verification_status": v_res.verification_status,
                    "verification_passed": v_res.verification_status == "PASSED",
                    "confidence": cp.confidence,
                    "disagreement": cp.disagreement,
                },
            }

            lc_audit_record: Optional[Dict[str, Any]] = None
            if baseline_mode == "rema":
                from retrace_mamr.recovery.heuristic import RecoveryDecision
                decision = RecoveryDecision(
                    action="FINISH" if turn_idx == max_turns else "CONTINUE",
                    reason="rema_baseline_no_recovery",
                    baseline_mode="rema",
                )
            elif baseline_mode in ("learned_controller", "m7_retrace") and learned_controller is not None:
                eligible_depths = [
                    d for d in range(1, min(k_window, len(buffer.checkpoints)) + 1)
                    if buffer.checkpoints[-d].verification_status == "PASSED"
                    and getattr(buffer.checkpoints[-d], "eligible_for_recovery", False)
                ]
                latest_age = max(0, turn_idx - buffer.checkpoints[-1].turn_index) if buffer.checkpoints else 0
                token_savings_est = (
                    max(0, int(buffer.checkpoints[-eligible_depths[0]].token_offset))
                    if eligible_depths
                    else 0
                )
                lc_features = state_to_features(
                    turn_index=turn_idx,
                    max_turns=max_turns,
                    disagreement_score=cp.disagreement_score,
                    causal_influence=cp.causal_influence,
                    checkpoint_verification_status=v_res.verification_status,
                    checkpoint_eligibility=bool(v_res.eligible_for_recovery),
                    checkpoint_confidence=cp.confidence,
                    eligible_depths=eligible_depths,
                    latest_checkpoint_age=latest_age,
                    recent_answers=recent_answers,
                    recent_error_flag=v_res.verification_status == "FAILED",
                    revision_count=consecutive_revisions,
                    restart_count=restart_count,
                    has_valid_answer=bool(extracted_ans),
                    token_usage_before_action=total_tokens,
                    checkpoint_token_savings_estimate=token_savings_est,
                )
                decision, lc_audit_record = learned_controller.select_recovery_decision(
                    lc_features, state, executor, fallback_controller=controller
                )
            else:
                decision = controller.choose_action(state)
            store.save_checkpoint(cp)

            exec_out = executor.execute_action(decision, state)
            recovery_events.append(exec_out["event"])

            # Commit current checkpoint to buffer only AFTER action execution
            # (never append if a rollback or full restart succeeded and discarded it).
            action_discarded_current = (
                exec_out.get("execution_status") == "succeeded"
                and (decision.action.startswith("ROLLBACK_") or decision.action == "FULL_RESTART")
            )
            if not action_discarded_current and (
                decision.action in ("CONTINUE", "FINISH") or v_res.verification_status == "PASSED"
            ):
                buffer.append(cp)

            turn_history.append({
                "turn": turn_idx,
                "checkpoint_id": cp.checkpoint_id,
                "verification_status": v_res.verification_status,
                "eligible": v_res.eligible_for_recovery,
                "extracted_answer": extracted_ans,
                "action": decision.action,
                "execution_status": exec_out["execution_status"],
                "decision_reason": decision.reason,
                "controller_audit": lc_audit_record,
            })

            discarded_tokens_total += exec_out["discarded_token_count"]
            if decision.action not in ("CONTINUE", "FINISH"):
                recovery_action_count += 1

            if decision.action == "FINISH":
                break
            elif decision.action == "CONTINUE":
                consecutive_revisions = 0
                revision_addon = ""
                active_context = buffer.format_compact_progress()
            elif decision.action == "REVISE_LAST":
                consecutive_revisions += 1
                revision_addon = exec_out["revision_prompt_addon"]
            elif decision.action.startswith("ROLLBACK_"):
                consecutive_revisions = 0
                revision_addon = ""
                active_context = exec_out["new_context"]
                if exec_out.get("execution_status") == "succeeded":
                    latest_retained = buffer.get_latest()
                    final_extracted_answer = latest_retained.extracted_answer if latest_retained else None
                    recent_answers = [c.extracted_answer for c in buffer.checkpoints]
            elif decision.action == "FULL_RESTART":
                consecutive_revisions = 0
                revision_addon = ""
                restart_count += 1
                active_context = ""
                final_extracted_answer = None
                recent_answers = []

            if total_tokens >= token_budget:
                break

        # Final evaluation using Phase 2 AnswerEvaluator (only after loop finishes!)
        ground_truth = final_answer or reference_answer
        is_correct = AnswerEvaluator.is_correct(final_extracted_answer, ground_truth) if ground_truth else False
        recovery_used = recovery_action_count > 0
        heuristic_utility = reward_calc.compute_retrace_recovery_utility(
            is_final_correct=is_correct,
            recovery_used=recovery_used,
            discarded_tokens=discarded_tokens_total,
        )

        return {
            "id": question_id,
            "question": question,
            "reference_answer": reference_answer,
            "final_answer": final_answer,
            "baseline_mode": baseline_mode,
            "extracted_answer": final_extracted_answer,
            "is_correct": is_correct,
            "turns_executed": len(turn_history),
            "total_tokens": total_tokens,
            "discarded_tokens": discarded_tokens_total,
            "recovery_action_count": recovery_action_count,
            "restart_count": restart_count,
            "heuristic_utility_metric": round(heuristic_utility, 5),
            "inference_time_s": round(time.time() - t_start, 3),
            "turn_history": turn_history,
            "recovery_events": recovery_events,
        }
