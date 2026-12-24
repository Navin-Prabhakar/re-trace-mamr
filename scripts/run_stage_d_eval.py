"""Stage D: Clean-Room Auditable Evaluation Runner (Roadmap pp. 18, 21-22, 26).

Runs a single method (`m0_direct`, `m1_stop`, `m3_revise`, `m4_matched_reset`,
`m4b_tuned_restart`, `heuristic`, etc.) on a benchmark slice (`--start_idx`..`--end_idx`)
for a given seed, flushing each question immediately to `turns.jsonl`,
`decisions.jsonl`, and `grades.jsonl`, and writing `manifest.json` + `summary.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline
from retrace_mamr.data_loader import DatasetLoader
from retrace_mamr.eval.audit_schema import (
    SUMMARY_COLUMNS,
    _read_jsonl,
    build_manifest,
    rebuild_summary_from_saved_rows,
    stable_digest,
)
from retrace_mamr.eval.baseline_comparison import seed_everything
from retrace_mamr.eval.evaluator import AnswerEvaluator


def _load_records(dataset: str, start_idx: int, end_idx: Optional[int]) -> List[Dict[str, Any]]:
    ds_path = Path(dataset)
    if ds_path.exists() and ds_path.is_file():
        rows: List[Dict[str, Any]] = []
        with ds_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    else:
        rows = DatasetLoader.load_benchmark(dataset, max_samples=end_idx)
    stop = end_idx if end_idx is not None else len(rows)
    return rows[start_idx:stop]


def run_stage_d_eval(
    *,
    dataset: str = "data/math500_test.jsonl",
    method: str = "heuristic",
    seed: int = 42,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    max_turns: int = 4,
    token_budget: int = 4096,
    memory_k: int = 3,
    backend: str = "mock",
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    device: str = "cpu",
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    output_dir: str = "results/stage_d/heuristic_s42",
    controller_dir: Optional[str] = None,
    client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Executes Stage D evaluation with per-question incremental flush and resume."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_dir = out_path / "pipeline_logs"

    records = _load_records(dataset, start_idx, end_idx)
    llm = client or LLMClient(
        backend=backend,
        model_name=model_name,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        allow_mock_fallback=False,
    )
    pipeline = TwoAgentPipeline(
        client=llm,
        enable_memory=True,
        enable_verification=True,
        memory_k=memory_k,
    )
    loaded_controller = None
    if method == "m7_retrace" and controller_dir:
        from retrace_mamr.recovery.value_controller import ActionValueController
        loaded_controller = ActionValueController.load(controller_dir)

    turns_path = out_path / "turns.jsonl"
    decisions_path = out_path / "decisions.jsonl"
    grades_path = out_path / "grades.jsonl"

    existing_grades = _read_jsonl(grades_path)
    completed_eps = {str(g.get("episode_id")) for g in existing_grades}

    manifest = build_manifest(
        dataset_source=dataset,
        revision="stage_d_v1",
        split="test",
        items=records,
        seed_derivation={"seed": seed, "start_idx": start_idx, "end_idx": end_idx},
        model_id=model_name,
        tokenizer_id=model_name,
        actual_backend=llm.actual_backend,
        prompt_hashes={"meta": "default", "reasoner": "default"},
        generation_settings={
            "method": method,
            "max_turns": max_turns,
            "token_budget": token_budget,
            "memory_k": memory_k,
        },
        device=llm.actual_device,
        config={"method": method, "seed": seed, "start_idx": start_idx, "end_idx": end_idx},
    )
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for offset, rec in enumerate(records, start=1):
        idx = start_idx + offset
        qid = str(rec.get("id", idx))
        episode_id = f"{method}_s{seed}_q{qid}"
        if episode_id in completed_eps:
            continue

        question = rec.get("question") or rec.get("problem", "")
        ref_ans = rec.get("reference_answer") or rec.get("answer", "")
        fin_ans = rec.get("final_answer", "")
        gold = fin_ans or ref_ans

        seed_everything(seed * 10000 + idx)
        t0 = time.time()
        res = pipeline.solve_problem_with_recovery(
            question=question,
            question_id=qid,
            reference_answer=ref_ans,
            final_answer=fin_ans,
            max_turns=max_turns,
            token_budget=token_budget,
            baseline_mode=method,
            log_dir=str(log_dir),
            learned_controller=loaded_controller,
        )
        elapsed_ep = round(time.time() - t0, 3)

        turn_hist = res.get("turn_history", [])
        n_turns = max(1, len(turn_hist))
        per_turn_tok = int(res.get("total_tokens", 0)) // n_turns
        rem_tok = int(res.get("total_tokens", 0)) % n_turns
        per_turn_t = round(elapsed_ep / n_turns, 3)

        ep_turns: List[Dict[str, Any]] = []
        ep_decisions: List[Dict[str, Any]] = []
        for t_i, h in enumerate(turn_hist, start=1):
            tok_i = per_turn_tok + (rem_tok if t_i == n_turns else 0)
            ep_turns.append({
                "episode_id": episode_id,
                "turn_id": int(h.get("turn", t_i)),
                "role": "planner+solver",
                "candidate": h.get("extracted_answer"),
                "validation_status": h.get("verification_status", "NOT_CHECKED"),
                "tokens_generated": tok_i,
                "time_per_call": per_turn_t,
                "revision": "stage_d_v1",
            })
            ep_decisions.append({
                "episode_id": episode_id,
                "turn_id": int(h.get("turn", t_i)),
                "state_digest": stable_digest({"ep": episode_id, "turn": t_i}),
                "eligible_checkpoint_ids": [h.get("checkpoint_id")] if h.get("eligible") else [],
                "chosen_action": h.get("action"),
                "executed_action": h.get("action"),
                "execution_status": h.get("execution_status"),
                "reason": h.get("decision_reason", ""),
                "controller_audit": h.get("controller_audit"),
            })

        init_ans = turn_hist[0].get("extracted_answer") if turn_hist else None
        init_ok = AnswerEvaluator.is_correct(init_ans, gold) if (gold and init_ans is not None) else False
        fin_ok = bool(res.get("is_correct", False))
        grade_row = {
            "episode_id": episode_id,
            "question_id": qid,
            "extracted_answer": res.get("extracted_answer"),
            "offline_reference_hash": stable_digest(gold),
            "initial_correctness": init_ok,
            "final_correctness": fin_ok,
            "timeout": int(res.get("total_tokens", 0)) >= token_budget,
        }

        with turns_path.open("a", encoding="utf-8") as fh:
            for row in ep_turns:
                fh.write(json.dumps(row) + "\n")
        with decisions_path.open("a", encoding="utf-8") as fh:
            for row in ep_decisions:
                fh.write(json.dumps(row) + "\n")
        with grades_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(grade_row) + "\n")

        completed_eps.add(episode_id)

    summary_row = rebuild_summary_from_saved_rows(out_path)
    with (out_path / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        writer.writerow(summary_row)
    return summary_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage D Auditable Evaluation Runner")
    parser.add_argument("--dataset", default="data/math500_test.jsonl")
    parser.add_argument("--method", default="heuristic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--token_budget", type=int, default=4096)
    parser.add_argument("--memory_k", type=int, default=3)
    parser.add_argument("--backend", default="mock", choices=["mock", "huggingface", "api"])
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--controller_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    summary = run_stage_d_eval(**vars(args))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
