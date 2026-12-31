"""Shared read-only snapshot builder for Vercel static dashboard and local frontend."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def _summarize_phase6(path: Path, root: Path) -> dict[str, Any]:
    if not path.exists():
        return {"available": False, "total_events": 0, "unique_trajectories": 0, "action_counts": {}}
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    action_counts = dict(Counter(event.get("action", "UNKNOWN") for event in events))
    trajectory_ids = {event.get("trajectory_id") or event.get("problem_id") for event in events}
    return {
        "available": True,
        "total_events": len(events),
        "unique_trajectories": len(trajectory_ids),
        "action_counts": action_counts,
        "source": str(path.relative_to(root)),
    }


def _summarize_controller(meta_path: Path, val_path: Path, hist_path: Path) -> dict[str, Any]:
    meta = _read_json(meta_path, {})
    val = _read_json(val_path, {})
    history = _read_json(hist_path, [])
    if not meta and not val:
        return {"available": False}
    tm = meta.get("training_metadata", {})
    splits = tm.get("split_counts", {})
    total_examples = sum(int(v) for v in splits.values()) if splits else None
    compact_history = [
        {
            "epoch": row.get("epoch"),
            "train_accuracy": row.get("train_accuracy"),
            "val_accuracy": row.get("val_accuracy"),
            "val_macro_f1": row.get("val_macro_f1"),
            "train_loss": row.get("train_loss"),
            "val_loss": row.get("val_loss"),
        }
        for row in (history if isinstance(history, list) else [])
    ]
    return {
        "available": True,
        "model_config": meta.get("model_config", {}),
        "seed": tm.get("seed"),
        "device": tm.get("device"),
        "epochs_run": tm.get("epochs_run"),
        "best_epoch": tm.get("best_epoch"),
        "selection_metric": tm.get("selection_metric"),
        "class_weighting": tm.get("class_weighting"),
        "split_counts": splits,
        "total_examples": total_examples,
        "class_distributions": tm.get("class_distributions", {}),
        "validation_metrics": val,
        "training_history": compact_history,
        "python_version": tm.get("python_version"),
        "torch_version": tm.get("torch_version"),
        "evaluated_in_saved_gsm8k_phase9": False,
    }


def _summarize_phase3_pilots(phase3_dir: Path) -> list[dict[str, Any]]:
    if not phase3_dir.exists():
        return []
    pilots: list[dict[str, Any]] = []
    for path in sorted(phase3_dir.glob("phase3_eval_*.json")):
        payload = _read_json(path, {})
        metrics = payload.get("metrics", {})
        cfg = payload.get("config", {})
        pilots.append(
            {
                "file": path.name,
                "timestamp": payload.get("timestamp"),
                "backend": metrics.get("backend") or cfg.get("backend") or "unknown",
                "model_name": str(metrics.get("model_name") or cfg.get("model_name") or "").split("/")[-1] or "unknown",
                "total_questions": metrics.get("total_questions"),
                "correct_answers": metrics.get("correct_answers"),
                "accuracy_pct": metrics.get("accuracy"),
                "avg_tokens_per_q": metrics.get("avg_tokens_per_q"),
                "total_inference_time_s": metrics.get("total_inference_time_s"),
            }
        )
    return pilots


def _rows_from_comparison_json(path: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    data = _read_json(path, {})
    methods = data.get("methods", {})
    if not isinstance(methods, dict) or not methods:
        return [], data
    rows: list[dict[str, str]] = []
    seeds = data.get("seeds", [])
    num_seeds = str(len(seeds)) if seeds else ""
    for method, stats in methods.items():
        rows.append(
            {
                "method": method,
                "num_seeds": num_seeds,
                "pass_at_1_mean": f"{stats.get('pass_at_1', {}).get('mean', 0.0):.4f}",
                "pass_at_1_std": f"{stats.get('pass_at_1', {}).get('std', 0.0):.4f}",
                "recovery_success_rate_mean": f"{stats.get('recovery_success_rate', {}).get('mean', 0.0):.4f}",
                "avg_tokens_mean": f"{stats.get('avg_tokens_per_problem', {}).get('mean', 0.0):.4f}",
                "discarded_token_ratio_mean": f"{stats.get('avg_discarded_token_ratio', {}).get('mean', 0.0):.4f}",
                "full_restart_count_mean": f"{stats.get('full_restart_count', {}).get('mean', 0.0):.4f}",
                "rollback_count_mean": f"{stats.get('rollback_count', {}).get('mean', 0.0):.4f}",
                "invalid_rollback_rate_mean": f"{stats.get('invalid_rollback_rate', {}).get('mean', 0.0):.4f}",
            }
        )
    return rows, data


def build_dashboard_snapshot(root: Path) -> dict[str, Any]:
    """Assemble all saved ReTrace-MAMR Phase 3/6/8/9 data into one read-only snapshot."""
    baseline_path = root / "results/phase9/tables/main_baseline_comparison.csv"
    ablation_path = root / "results/phase9/tables/ablation_comparison.csv"
    report_path = root / "results/phase9/PHASE9_EVALUATION_REPORT.md"
    baseline_json_path = root / "results/phase9/baseline_comparison_gsm8k.json"

    math_baseline_csv = root / "results/phase9_math500/tables/main_baseline_comparison.csv"
    math_ablation_csv = root / "results/phase9_math500/tables/ablation_comparison.csv"
    math_baseline_json_path = root / "results/phase9_math500/baseline_comparison_math500.json"
    math_report_path = root / "results/phase9_math500/PHASE9_EVALUATION_REPORT.md"

    phase6_path = root / "results/phase6/recovery_events.jsonl"
    ctrl_meta_path = root / "checkpoints/controller/controller_metadata.json"
    ctrl_val_path = root / "checkpoints/controller/validation_metrics.json"
    ctrl_hist_path = root / "checkpoints/controller/training_history.json"

    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    baseline_json = _read_json(baseline_json_path, {})

    math_json_rows, math_json = _rows_from_comparison_json(math_baseline_json_path)
    math_baselines = _read_csv(math_baseline_csv) or math_json_rows
    math_ablations = _read_csv(math_ablation_csv)

    dataset_match = re.search(r"\*\*Dataset:\*\* `([^`]+)` \((\d+) problems\)", report)
    seed_match = re.search(r"\*\*Seeds:\*\* `\[([^]]+)\]`", report)
    model_match = re.search(r"\*\*Base Model:\*\* `([^`]+)`", report)
    seeds = []
    if seed_match:
        seeds = [int(value.strip()) for value in seed_match.group(1).split(",") if value.strip()]

    phase6_summary = _summarize_phase6(phase6_path, root)
    controller_summary = _summarize_controller(ctrl_meta_path, ctrl_val_path, ctrl_hist_path)
    phase3_pilots = _summarize_phase3_pilots(root / "results/phase3")

    from retrace_mamr.eval.audit_schema import _read_jsonl

    stage_b_path = root / "results" / "stage_b_dev200" / "branches.jsonl"
    stage_b_summary: Dict[str, Any] = {}
    if stage_b_path.exists():
        b_rows = _read_jsonl(stage_b_path)
        by_act: Dict[str, Dict[str, float]] = {}
        qids_b = set()
        for r in b_rows:
            qids_b.add(str(r.get("question_id")))
            act = str(r.get("branch_action", ""))
            st = by_act.setdefault(act, {"n": 0, "u": 0.0, "g": 0.0, "t": 0.0, "rep": 0, "harm": 0})
            st["n"] += 1
            st["u"] += float(r.get("utility", 0.0))
            st["g"] += float(r.get("gain_over_stop", 0.0))
            st["t"] += float(r.get("incremental_tokens", 0.0))
            if act != "STOP":
                pref = bool(r.get("prefix_correct", False))
                fin = float(r.get("offline_score", 0.0)) > 0.5
                if not pref and fin:
                    st["rep"] += 1
                if pref and not fin:
                    st["harm"] += 1
        stage_b_summary = {
            "num_questions": len(qids_b),
            "total_branches": len(b_rows),
            "actions": [
                {
                    "action": act,
                    "count": int(st["n"]),
                    "mean_utility": round(st["u"] / max(1, st["n"]), 4),
                    "mean_gain_over_stop": round(st["g"] / max(1, st["n"]), 4),
                    "mean_extra_tokens": round(st["t"] / max(1, st["n"]), 1),
                    "repairs": int(st["rep"]),
                    "harms": int(st["harm"]),
                }
                for act, st in by_act.items()
            ],
        }

    stage_d_dir = root / "results" / "stage_d"
    stage_d_summary: Dict[str, Any] = {}
    stage_c_summary: Dict[str, Any] = {}

    stage_c_path = root / "results" / "stage_c_train500" / "branches.jsonl"
    if stage_c_path.exists():
        c_rows = _read_jsonl(stage_c_path)
        by_act_c: Dict[str, Dict[str, float]] = {}
        qids_c = set()
        for r in c_rows:
            qids_c.add(str(r.get("question_id")))
            act = str(r.get("branch_action", ""))
            st = by_act_c.setdefault(act, {"n": 0, "u": 0.0, "g": 0.0, "t": 0.0, "rep": 0, "harm": 0, "ok": 0})
            st["n"] += 1
            st["ok"] += float(r.get("offline_score", 0.0))
            st["u"] += float(r.get("utility", 0.0))
            st["g"] += float(r.get("gain_over_stop", 0.0))
            st["t"] += float(r.get("incremental_tokens", 0.0))
            if act != "STOP":
                pref = bool(r.get("prefix_correct", False))
                fin = float(r.get("offline_score", 0.0)) > 0.5
                if not pref and fin:
                    st["rep"] += 1
                if pref and not fin:
                    st["harm"] += 1
        stage_c_summary = {
            "num_questions": len(qids_c),
            "total_branches": len(c_rows),
            "actions": [
                {
                    "action": act,
                    "count": int(st["n"]),
                    "acc_pct": round(100.0 * st["ok"] / max(1, st["n"]), 2),
                    "mean_utility": round(st["u"] / max(1, st["n"]), 4),
                    "mean_gain_over_stop": round(st["g"] / max(1, st["n"]), 4),
                    "mean_extra_tokens": round(st["t"] / max(1, st["n"]), 1),
                    "repairs": int(st["rep"]),
                    "harms": int(st["harm"]),
                }
                for act, st in by_act_c.items()
            ],
            "controller_20f": _read_json(root / "checkpoints/value_controller_500/value_controller_metadata.json", {}),
            "controller_parity6": _read_json(root / "checkpoints/value_controller_500_p6/value_controller_metadata.json", {}),
        }

    if stage_d_dir.exists():
        d_specs = (
            ("m0_direct", "m0_direct_s42_p*", "strict 4k"),
            ("m1_stop", "m1_stop_s42_p*", "strict 4k"),
            ("m2_cont", "m2_cont_s42_p*", "strict 4k"),
            ("m4_cap4k", "m4_cap4k_s42_p*", "strict 4k"),
            ("heur_cap4k", "heur_cap4k_s42_p*", "strict 4k"),
            ("budget_aware", "budget_aware_s42_p*", "strict 4k"),
            ("m7_v1_20f", "m7_retrace_s42_p*", "strict 4k"),
            ("m7_v2_p6", "m7_p6_s42_p*", "strict 4k"),
            ("m4_matched_reset", "m4_matched_reset_s42_p*", "pre-cap"),
            ("heuristic", "heuristic_s42_p*", "pre-cap"),
        )
        d_methods: List[Dict[str, Any]] = []
        d_scores: Dict[str, Dict[str, float]] = {}
        for m, pat, cap_label in d_specs:
            grade_files = sorted(stage_d_dir.glob(f"{pat}/grades.jsonl"))
            turn_files = sorted(stage_d_dir.glob(f"{pat}/turns.jsonl"))
            dec_files = sorted(stage_d_dir.glob(f"{pat}/decisions.jsonl"))
            if not grade_files:
                continue
            grades = [r for p in grade_files for r in _read_jsonl(p)]
            turns = [r for p in turn_files for r in _read_jsonl(p)]
            decs = [r for p in dec_files for r in _read_jsonl(p)]
            d_scores[m] = {str(g["question_id"]): (1.0 if g.get("final_correctness") else 0.0) for g in grades}
            ep_tok: Dict[str, int] = {}
            for t in turns:
                ep = str(t.get("episode_id"))
                ep_tok[ep] = ep_tok.get(ep, 0) + int(t.get("tokens_generated", 0))
            n = len(grades)
            acc = sum(d_scores[m].values()) / max(1, n)
            rep = sum(1 for g in grades if not g.get("initial_correctness") and g.get("final_correctness"))
            harm = sum(1 for g in grades if g.get("initial_correctness") and not g.get("final_correctness"))
            tok = sum(ep_tok.values()) / max(1, n)
            over_4k = sum(1 for v in ep_tok.values() if v > 4096)
            to_cnt = sum(1 for g in grades if g.get("timeout"))
            ct = sum(1 for d in decs if d.get("executed_action") == "CONTINUE")
            rb = sum(1 for d in decs if str(d.get("executed_action", "")).startswith("ROLLBACK_"))
            rs = sum(1 for d in decs if d.get("executed_action") == "FULL_RESTART")
            rv = sum(1 for d in decs if d.get("executed_action") == "REVISE_LAST")
            d_methods.append({
                "method": m,
                "cap": cap_label,
                "n": n,
                "pass_at_1_pct": round(acc * 100.0, 2),
                "mean_tokens": round(tok, 1),
                "over_4096": over_4k,
                "timeouts": to_cnt,
                "repairs": rep,
                "harms": harm,
                "continues": ct,
                "revisions": rv,
                "rollbacks": rb,
                "restarts": rs,
            })
        if d_methods:
            d_paired: List[Dict[str, Any]] = []
            from scripts.rebuild_paper_tables import exact_mcnemar_pvalue, paired_question_bootstrap
            for a, b_name in (
                ("m1_stop", "m0_direct"),
                ("m2_cont", "m0_direct"),
                ("m2_cont", "m1_stop"),
                ("m4_cap4k", "m1_stop"),
                ("heur_cap4k", "m1_stop"),
                ("m7_v1_20f", "m1_stop"),
                ("m7_v2_p6", "m1_stop"),
                ("heur_cap4k", "m4_cap4k"),
                ("m2_cont", "heur_cap4k"),
                ("budget_aware", "heur_cap4k"),
                ("budget_aware", "m1_stop"),
                ("m2_cont", "budget_aware"),
                ("heuristic", "m1_stop"),
                ("heuristic", "m4_matched_reset"),
            ):
                if a in d_scores and b_name in d_scores and len(d_scores[a]) == 500 and len(d_scores[b_name]) == 500:
                    boot = paired_question_bootstrap(d_scores[a], d_scores[b_name], n_resamples=5000, seed=42)
                    qids = sorted(set(d_scores[a]) & set(d_scores[b_name]))
                    b = sum(1 for q in qids if d_scores[a][q] > 0.5 and d_scores[b_name][q] < 0.5)
                    c = sum(1 for q in qids if d_scores[a][q] < 0.5 and d_scores[b_name][q] > 0.5)
                    d_paired.append({
                        "comparison": f"{a} vs {b_name}",
                        "delta_pp": boot["delta"],
                        "ci_low": boot["ci_low"],
                        "ci_high": boot["ci_high"],
                        "wins": b,
                        "losses": c,
                        "mcnemar_p": round(exact_mcnemar_pvalue(b, c), 4),
                    })
            stage_d_summary = {
                "dataset": "MATH-500 (Full Test, Seed 42)",
                "methods": d_methods,
                "paired_tests": d_paired,
            }

    stage_d_gsm8k_dir = root / "results" / "stage_d_gsm8k"
    stage_d_gsm8k_summary: Dict[str, Any] = {}
    if stage_d_gsm8k_dir.exists():
        g_methods: List[Dict[str, Any]] = []
        g_scores: Dict[str, Dict[str, float]] = {}
        for m, pat in (
            ("m1_stop", "m1_stop_s42_p*"),
            ("m2_cont", "continue_only_s42_p*"),
            ("m4_matched_reset", "m4_matched_reset_s42_p*"),
            ("heuristic", "heuristic_s42_p*"),
            ("budget_aware", "budget_aware_s42_p*"),
        ):
            g_files = sorted(stage_d_gsm8k_dir.glob(f"{pat}/grades.jsonl"))
            t_files = sorted(stage_d_gsm8k_dir.glob(f"{pat}/turns.jsonl"))
            d_files = sorted(stage_d_gsm8k_dir.glob(f"{pat}/decisions.jsonl"))
            if not g_files:
                continue
            grades = [r for p in g_files for r in _read_jsonl(p)]
            turns = [r for p in t_files for r in _read_jsonl(p)]
            decs = [r for p in d_files for r in _read_jsonl(p)]
            g_scores[m] = {str(g["question_id"]): (1.0 if g.get("final_correctness") else 0.0) for g in grades}
            ep_tok: Dict[str, int] = {}
            for t in turns:
                ep = str(t.get("episode_id"))
                ep_tok[ep] = ep_tok.get(ep, 0) + int(t.get("tokens_generated", 0))
            n = len(grades)
            acc = sum(g_scores[m].values()) / max(1, n)
            rep = sum(1 for g in grades if not g.get("initial_correctness") and g.get("final_correctness"))
            harm = sum(1 for g in grades if g.get("initial_correctness") and not g.get("final_correctness"))
            to_cnt = sum(1 for g in grades if g.get("timeout"))
            g_methods.append({
                "method": m,
                "cap": "strict 4k",
                "n": n,
                "pass_at_1_pct": round(acc * 100.0, 2),
                "mean_tokens": round(sum(ep_tok.values()) / max(1, n), 1),
                "timeouts": to_cnt,
                "repairs": rep,
                "harms": harm,
                "continues": sum(1 for d in decs if d.get("executed_action") == "CONTINUE"),
                "revisions": sum(1 for d in decs if d.get("executed_action") == "REVISE_LAST"),
                "rollbacks": sum(1 for d in decs if str(d.get("executed_action", "")).startswith("ROLLBACK_")),
                "restarts": sum(1 for d in decs if d.get("executed_action") == "FULL_RESTART"),
            })
        if g_methods:
            from scripts.rebuild_paper_tables import exact_mcnemar_pvalue, paired_question_bootstrap
            g_paired: List[Dict[str, Any]] = []
            for a, b_name in (
                ("heuristic", "m1_stop"),
                ("heuristic", "m2_cont"),
                ("heuristic", "m4_matched_reset"),
                ("m4_matched_reset", "m1_stop"),
                ("m2_cont", "m1_stop"),
                ("budget_aware", "m1_stop"),
                ("budget_aware", "m2_cont"),
                ("budget_aware", "m4_matched_reset"),
                ("budget_aware", "heuristic"),
            ):
                if a in g_scores and b_name in g_scores and len(g_scores[a]) == 1319 and len(g_scores[b_name]) == 1319:
                    boot = paired_question_bootstrap(g_scores[a], g_scores[b_name], n_resamples=5000, seed=42)
                    qids = sorted(set(g_scores[a]) & set(g_scores[b_name]))
                    w = sum(1 for q in qids if g_scores[a][q] > 0.5 and g_scores[b_name][q] < 0.5)
                    l = sum(1 for q in qids if g_scores[a][q] < 0.5 and g_scores[b_name][q] > 0.5)
                    g_paired.append({
                        "comparison": f"{a} vs {b_name}",
                        "delta_pp": boot["delta"],
                        "ci_low": boot["ci_low"],
                        "ci_high": boot["ci_high"],
                        "wins": w,
                        "losses": l,
                        "mcnemar_p": round(exact_mcnemar_pvalue(w, l), 4),
                    })
            stage_d_gsm8k_summary = {
                "dataset": "GSM8K (Full Test, Seed 42)",
                "methods": g_methods,
                "paired_tests": g_paired,
            }

    tracked = [
        p
        for p in (
            baseline_path,
            ablation_path,
            report_path,
            math_baseline_json_path,
            math_baseline_csv,
            math_ablation_csv,
            math_report_path,
            phase6_path,
            ctrl_meta_path,
            ctrl_val_path,
            stage_b_path,
            stage_d_dir / "heuristic_s42_p2" / "grades.jsonl",
        )
        if p.exists()
    ]
    last_updated = None
    if tracked:
        latest = max(p.stat().st_mtime for p in tracked)
        last_updated = datetime.fromtimestamp(latest).astimezone().isoformat(timespec="minutes")

    math_main_done = bool(math_baselines)
    math_full_done = math_report_path.exists() and bool(math_ablations)

    if math_full_done:
        math_status = "completed_snapshot"
        math_detail = "Saved Math500 evaluation: 25 questions, three seeds, eight methods, and nine component or memory variants on Qwen2.5-3B-Instruct."
    elif math_main_done:
        math_status = "main_completed_ablations_pending"
        math_detail = (
            f"Saved Math500 comparison ({len(math_baselines)} methods, 24 raw runs) "
            "using the Dec 9 controller; 27-variant ablation sweep is running on PARAM Rudra."
        )
    else:
        math_status = "in_progress_pipeline"
        math_detail = "No saved Math500 benchmark results are present in this workspace snapshot."

    datasets_covered = ["GSM8K (25 x 3 seeds)"]
    if math_main_done:
        datasets_covered.append("MATH-500 (25 x 3 seeds main)")

    limitations = [
        "GSM8K and Math500 results cover 25-question subsets over three seeds (42, 123, 456) on frozen Qwen2.5-3B-Instruct, not full-test benchmarks.",
        "GSM8K ran before the Dec 9 controller retrain; Math500 used the retrained Dec 9 controller.",
        "The Dec 9 controller checkpoint reports 382 examples split 273/45/64 and best validation macro-F1 1.00 at epoch 26; validation contains no ROLLBACK_1/2/3 examples, and no saved test-split metrics or split files are included.",
        "The action log contains 829 events across 230 trajectory identifiers without dataset labels.",
        "Exact PARAM Rudra CPU, RAM, CUDA driver, and resolved decoding settings are not preserved in benchmark result summaries.",
        "Discarded-token ratio values above 1.0 occur in saved GSM8K Full Restart aggregates (1.3003) and should not be interpreted as literal percentages.",
    ]
    if math_main_done and not math_full_done:
        limitations.insert(1, "MATH-500 main baseline comparisons (24 runs) are saved and displayed, while MATH-500 component ablations are still running on PARAM Rudra.")

    return {
        "project": "ReTrace-MAMR",
        "evaluation_snapshot": {
            "dataset": ", ".join(datasets_covered),
            "questions_per_seed": int(dataset_match.group(2)) if dataset_match else 25,
            "seeds": seeds,
            "base_model": model_match.group(1).split("/")[-1] if model_match else "Qwen2.5-3B-Instruct",
            "compute_hardware": "PARAM Rudra GPU partition; A100 80GB allocation reported in cluster logs",
            "backbone_updated": False,
            "source": "Saved GSM8K and Math500 benchmarks, recovery logs, controller metrics, and development runs",
            "last_updated_local": last_updated,
        },
        "published_base_paper": {
            "citation": "Zhang et al., ICLR 2026, Table 11 (Appendix H.6), Qwen2.5-3B-Instruct.",
            "note": "Published scores use the paper's MATH-trained RL protocol; local runs use frozen Qwen2.5-3B-Instruct on 25-question subsets.",
            "rows": [
                {"method": "ReMA", "gsm8k": 0.8317, "math500": 0.6260},
                {"method": "Dr. MAMR", "gsm8k": 0.8537, "math500": 0.6620},
            ],
        },
        "dataset_status": {
            "GSM8K": {
                "status": "completed_snapshot",
                "detail": "Saved 25-question, three-seed GSM8K method and component comparisons on frozen Qwen2.5-3B-Instruct (before the Dec 9 controller retrain).",
            },
            "MATH-500": {
                "status": math_status,
                "detail": math_detail,
            },
        },
        "phase3_pilots": phase3_pilots,
        "phase6_collection": phase6_summary,
        "controller_training": controller_summary,
        "baselines": _read_csv(baseline_path),
        "ablations": _read_csv(ablation_path),
        "math500_baselines": math_baselines,
        "math500_ablations": math_ablations,
        "paired_tests": baseline_json.get("paired_tests", {}),
        "math500_paired_tests": math_json.get("paired_tests", {}),
        "stage_b_dev200": stage_b_summary,
        "stage_c_train500": stage_c_summary,
        "stage_d_math500": stage_d_summary,
        "stage_d_gsm8k": stage_d_gsm8k_summary,
        "limitations": limitations,
    }
