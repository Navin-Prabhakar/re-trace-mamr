"""Stage B: Controlled Counterfactual Branch Pilot Runner.

At one shared prefix state per problem, evaluates STOP (offline, 0 extra tokens)
and branches feasible actions (CONTINUE, REVISE_LAST, ROLLBACK_1, FULL_RESTART)
with R independent repeats under identical remaining budget, computing:
    U(s, a) = mean_R[correct - lambda * extra_tokens / B]
    Gain(s, a) = U(s, a) - U(s, stop)

Outputs Stage A auditable artifacts (`manifest.json`, `branches.jsonl`,
and `branch_summary.json`) to `--output_dir`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.data_loader import DatasetLoader
from retrace_mamr.eval.audit_schema import build_manifest, stable_digest
from retrace_mamr.eval.baseline_comparison import seed_everything
from retrace_mamr.eval.evaluator import AnswerEvaluator
from retrace_mamr.memory import CheckpointBuffer, CheckpointBuilder, CheckpointVerifier, SelectiveReplayEngine
from retrace_mamr.recovery.features import state_to_features
from retrace_mamr.causal.influence import CausalInfluenceEngine


def _load_questions(dataset: str, num_questions: int, start_idx: int = 0, end_idx: Optional[int] = None) -> List[Dict[str, Any]]:
    ds_path = Path(dataset)
    if ds_path.exists() and ds_path.is_file():
        rows: List[Dict[str, Any]] = []
        with ds_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    else:
        rows = DatasetLoader.load_benchmark(dataset, max_samples=end_idx or num_questions)
    stop = end_idx if end_idx is not None else (start_idx + num_questions)
    return rows[start_idx:stop]


def _run_continuation(
    *,
    meta_agent: MetaThinkingAgent,
    reasoner_agent: ReasoningAgent,
    question: str,
    active_context: str,
    buffer: CheckpointBuffer,
    remaining_budget: int,
    continuation_turns: int,
    revision_addon: str = "",
) -> Dict[str, Any]:
    """Runs a common continuation policy after a branch action."""
    extra_tokens = 0
    latest_answer: Optional[str] = None
    ctx = active_context
    addon = revision_addon

    for _ in range(continuation_turns):
        if extra_tokens >= remaining_budget:
            return {"answer": latest_answer, "extra_tokens": extra_tokens, "terminal_status": "budget_exhausted"}

        compact_progress = buffer.format_compact_progress() if len(buffer) > 0 else ""
        meta_res = meta_agent.plan_next_step(problem=question, compact_progress=compact_progress)
        meta_tok = int(meta_res.get("tokens", 0))
        directive = meta_res.get("thought", "")
        if addon:
            directive = f"{directive}\n\n[Revision Instruction]\n{addon}"
            addon = ""

        r_res = reasoner_agent.reason_step(problem=question, meta_instruction=directive, active_context=ctx)
        r_tok = int(r_res.get("token_count", 0))
        extra_tokens += meta_tok + r_tok

        ans = AnswerEvaluator.extract_answer(r_res.get("output", ""))
        if ans is not None:
            latest_answer = ans

        if "[FINISH]" in directive or "[FINISH]" in r_res.get("output", ""):
            return {"answer": latest_answer, "extra_tokens": extra_tokens, "terminal_status": "finished"}

    return {"answer": latest_answer, "extra_tokens": extra_tokens, "terminal_status": "max_turns"}


def run_branch_pilot(
    *,
    dataset: str = "data/gsm8k_sample.jsonl",
    num_questions: int = 200,
    repeats: int = 2,
    max_turns: int = 4,
    token_budget: int = 4096,
    lambda_cost: float = 0.10,
    seed: int = 42,
    backend: str = "mock",
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    device: str = "cpu",
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    output_dir: str = "results/stage_b_branch_pilot",
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Executes the Stage B counterfactual branch pilot and writes auditable artifacts."""
    t_start = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    records = _load_questions(dataset, num_questions, start_idx=start_idx, end_idx=end_idx)
    llm = client or LLMClient(
        backend=backend,
        model_name=model_name,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        allow_mock_fallback=False,
    )
    meta_agent = MetaThinkingAgent(llm)
    reasoner_agent = ReasoningAgent(llm)
    builder = CheckpointBuilder(summary_max_chars=280, max_facts=5, max_equations=5)
    verifier = CheckpointVerifier()
    replay = SelectiveReplayEngine(token_budget=token_budget)

    branches_file = out_path / "branches.jsonl"
    completed_qids = set()
    existing_rows: List[Dict[str, Any]] = []
    if branches_file.exists():
        with branches_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    existing_rows.append(row)
                    completed_qids.add(str(row.get("question_id")))

    branches_out: List[Dict[str, Any]] = list(existing_rows)

    for offset, rec in enumerate(records, start=1):
        idx = start_idx + offset
        qid = str(rec.get("id", idx))
        if qid in completed_qids:
            continue
        question_rows: List[Dict[str, Any]] = []
        question = rec.get("question") or rec.get("problem", "")
        gold = rec.get("final_answer") or rec.get("reference_answer") or rec.get("answer", "")

        # Build a shared Turn-1 prefix deterministically
        seed_everything(seed + idx * 100)
        buffer = CheckpointBuffer(max_size=3, problem_id=qid)
        m1 = meta_agent.plan_next_step(problem=question, compact_progress="")
        r1 = reasoner_agent.reason_step(problem=question, meta_instruction=m1.get("thought", ""), active_context="")
        prefix_tokens = int(m1.get("tokens", 0)) + int(r1.get("token_count", 0))
        prefix_ans = AnswerEvaluator.extract_answer(r1.get("output", ""))
        prefix_correct = AnswerEvaluator.is_correct(prefix_ans, gold) if gold else False

        cp1 = builder.build_checkpoint(
            problem_id=qid,
            turn_id=1,
            agent_role="reasoner",
            reasoner_output=r1.get("output", ""),
            meta_output=m1.get("thought", ""),
            token_count=prefix_tokens,
            token_position=prefix_tokens,
            answer_belief=prefix_ans,
            equations=r1.get("equations"),
        )
        v1 = verifier.verify_and_attach(cp1)
        # Mirror pipeline.py online feature population for exact training-serving parity
        if cp1.confidence is None:
            raw_meta_conf = (r1.get("metadata") or {}).get("confidence")
            cp1.confidence = float(raw_meta_conf) if raw_meta_conf is not None else float(v1.verification_confidence or 0.0)
        if cp1.causal_influence is None:
            status_score = 1.0 if v1.verification_status == "PASSED" else (-1.0 if v1.verification_status == "FAILED" else 0.0)
            disagree_val = cp1.disagreement_score if cp1.disagreement_score is not None else 0.0
            step_delta = status_score * max(0.1, 1.0 - 0.5 * disagree_val)
            ci_engine = CausalInfluenceEngine()
            cp1.causal_influence = round(
                float(ci_engine.compute_step_causal_influence(r1.get("output", ""), [{"text": r1.get("output", ""), "delta_ell": step_delta, "role": "reasoner"}])),
                4,
            )

        # Compute state features against PRE-APPEND buffer to match pipeline.py choose_action()
        eligible_depths = [
            d for d in range(1, min(3, len(buffer.checkpoints)) + 1)
            if buffer.checkpoints[-d].verification_status == "PASSED"
            and getattr(buffer.checkpoints[-d], "eligible_for_recovery", False)
        ]
        state_feats = state_to_features(
            turn_index=1,
            max_turns=max_turns,
            disagreement_score=cp1.disagreement_score,
            causal_influence=cp1.causal_influence,
            checkpoint_verification_status=v1.verification_status,
            checkpoint_eligibility=bool(v1.eligible_for_recovery),
            checkpoint_confidence=cp1.confidence,
            eligible_depths=eligible_depths,
            latest_checkpoint_age=max(0, 1 - buffer.checkpoints[-1].turn_index) if buffer.checkpoints else 0,
            recent_answers=[prefix_ans],
            recent_error_flag=(v1.verification_status == "FAILED"),
            revision_count=0,
            restart_count=0,
            has_valid_answer=(prefix_ans is not None),
            token_usage_before_action=prefix_tokens,
            checkpoint_token_savings_estimate=0,
        )

        if v1.verification_status == "PASSED":
            buffer.append(cp1)

        parent_state_digest = stable_digest({"qid": qid, "turn": 1, "ans": prefix_ans, "tok": prefix_tokens})
        remaining_cap = max(1, token_budget - prefix_tokens)
        u_stop = 1.0 if prefix_correct else 0.0

        # Record STOP offline (0 extra tokens)
        question_rows.append({
            "split": "dev",
            "question_id": qid,
            "parent_state": parent_state_digest,
            "prefix_correct": prefix_correct,
            "state_features": state_feats,
            "branch_action": "STOP",
            "branch_role": "policy",
            "replicate": 0,
            "continuation_policy": "stop_offline",
            "sampling_probability": 1.0,
            "incremental_tokens": 0,
            "terminal_status": "stopped",
            "offline_score": u_stop,
            "utility": u_stop,
            "gain_over_stop": 0.0,
        })

        feasible_actions = ["CONTINUE", "REVISE_LAST", "FULL_RESTART"]
        if len(buffer.get_eligible_checkpoints()) >= 1:
            feasible_actions.append("ROLLBACK_1")

        for act_i, action in enumerate(feasible_actions):
            action_utilities: List[float] = []
            for rep in range(1, repeats + 1):
                seed_everything(seed + idx * 1000 + act_i * 50 + rep)
                branch_buf = copy.deepcopy(buffer)
                branch_ctx = branch_buf.format_compact_progress() if action == "CONTINUE" else ""
                rev_addon = (
                    "Revise the previous reasoning step and correct any arithmetic or logical error."
                    if action == "REVISE_LAST"
                    else ""
                )
                if action == "FULL_RESTART":
                    branch_buf.clear()
                    branch_ctx = ""
                elif action == "ROLLBACK_1":
                    rb_res = replay.execute_rollback(
                        problem=question,
                        problem_id=qid,
                        buffer=branch_buf,
                        rollback_depth=1,
                        latest_meta_directive=m1.get("thought", ""),
                    )
                    branch_ctx = rb_res.reconstructed_context if rb_res.success else ""

                cont = _run_continuation(
                    meta_agent=meta_agent,
                    reasoner_agent=reasoner_agent,
                    question=question,
                    active_context=branch_ctx,
                    buffer=branch_buf,
                    remaining_budget=remaining_cap,
                    continuation_turns=max(1, max_turns - 1),
                    revision_addon=rev_addon,
                )
                final_ans = cont["answer"] if cont["answer"] is not None else (prefix_ans if action != "FULL_RESTART" else None)
                final_correct = AnswerEvaluator.is_correct(final_ans, gold) if gold else False
                extra_tok = int(cont["extra_tokens"])
                utility = (1.0 if final_correct else 0.0) - lambda_cost * (extra_tok / max(1, token_budget))
                gain = utility - u_stop
                action_utilities.append(utility)

                question_rows.append({
                    "split": "dev",
                    "question_id": qid,
                    "parent_state": parent_state_digest,
                    "prefix_correct": prefix_correct,
                    "state_features": state_feats,
                    "branch_action": action,
                    "branch_role": "policy",
                    "replicate": rep,
                    "continuation_policy": "continue_only",
                    "sampling_probability": round(1.0 / len(feasible_actions), 4),
                    "incremental_tokens": extra_tok,
                    "terminal_status": cont["terminal_status"],
                    "offline_score": 1.0 if final_correct else 0.0,
                    "utility": round(utility, 6),
                    "gain_over_stop": round(gain, 6),
                })

        # Flush each question immediately so partial progress survives walltime limits
        with branches_file.open("a", encoding="utf-8") as fh:
            for row in question_rows:
                fh.write(json.dumps(row) + "\n")
        branches_out.extend(question_rows)
        completed_qids.add(qid)

    per_action_stats: Dict[str, Dict[str, float]] = {}
    for row in branches_out:
        act = str(row["branch_action"])
        st = per_action_stats.setdefault(act, {"n": 0, "sum_u": 0.0, "sum_gain": 0.0, "sum_tok": 0.0, "repair": 0, "harm": 0})
        st["n"] += 1
        st["sum_u"] += float(row.get("utility", 0.0))
        st["sum_gain"] += float(row.get("gain_over_stop", 0.0))
        st["sum_tok"] += float(row.get("incremental_tokens", 0.0))
        if act != "STOP":
            pref_ok = bool(row.get("prefix_correct", False))
            fin_ok = float(row.get("offline_score", 0.0)) > 0.5
            if not pref_ok and fin_ok:
                st["repair"] += 1
            if pref_ok and not fin_ok:
                st["harm"] += 1

    elapsed_s = round(time.time() - t_start, 3)
    manifest = build_manifest(
        dataset_source=dataset,
        revision="stage_b_pilot",
        split="dev",
        items=records,
        seed_derivation={"base_seed": seed, "repeats": repeats},
        model_id=model_name,
        tokenizer_id=model_name,
        actual_backend=llm.actual_backend,
        prompt_hashes={"meta": "default", "reasoner": "default"},
        generation_settings={"max_turns": max_turns, "token_budget": token_budget, "lambda_cost": lambda_cost},
        device=llm.actual_device,
        config={"num_questions": len(records), "repeats": repeats, "lambda_cost": lambda_cost},
    )
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "num_questions": len(records),
        "repeats": repeats,
        "total_branch_rows": len(branches_out),
        "elapsed_seconds": elapsed_s,
        "seconds_per_question": round(elapsed_s / max(1, len(records)), 3),
        "actions": {
            act: {
                "count": int(st["n"]),
                "mean_utility": round(st["sum_u"] / max(1, st["n"]), 5),
                "mean_gain_over_stop": round(st["sum_gain"] / max(1, st["n"]), 5),
                "mean_extra_tokens": round(st["sum_tok"] / max(1, st["n"]), 2),
                "repairs": int(st["repair"]),
                "harms": int(st["harm"]),
            }
            for act, st in per_action_stats.items()
        },
    }
    (out_path / "branch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B Counterfactual Branch Pilot")
    parser.add_argument("--dataset", default="data/gsm8k_sample.jsonl")
    parser.add_argument("--num_questions", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--token_budget", type=int, default=4096)
    parser.add_argument("--lambda_cost", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", default="mock", choices=["mock", "huggingface", "api"])
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", default="results/stage_b_branch_pilot")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=None)
    args = parser.parse_args()

    summary = run_branch_pilot(**vars(args))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
