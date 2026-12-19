"""Stage D Clean-Room Table & Paired Bootstrap Rebuilder (Roadmap pp. 10, 22-25).

Reads validated Stage A run directories (`manifest.json`, `turns.jsonl`,
`decisions.jsonl`, `grades.jsonl`) and produces:
  - `T2_main_comparison.csv`: Pass@1, Delta vs comparator, 50,000-draw paired
    question-level bootstrap 95% CI, exact McNemar p-value, mean tokens, p95 time.
  - `T3_mechanism_cost.csv`: trigger/revision/rollback/restart rates, repair/harm
    transitions, and token/time ledger.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrace_mamr.eval.audit_schema import _read_jsonl, validate_run_directory


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one_tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return min(1.0, 2.0 * p_one_tail)


def paired_question_bootstrap(
    scores_a: Dict[str, float],
    scores_b: Dict[str, float],
    *,
    n_resamples: int = 50000,
    seed: int = 42,
) -> Dict[str, float]:
    """Computes paired mean difference (A - B) and 95% percentile bootstrap CI."""
    common_qids = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if not common_qids:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_questions": 0}

    diffs = [scores_a[q] - scores_b[q] for q in common_qids]
    n = len(diffs)
    mean_diff = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "delta": round(mean_diff * 100.0, 2),
        "ci_low": round(boot_means[lo_idx] * 100.0, 2),
        "ci_high": round(boot_means[hi_idx] * 100.0, 2),
        "n_questions": n,
    }


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return float(s[idx])


def _load_run_metrics(run_dir: Path) -> Dict[str, Any]:
    ok, errs = validate_run_directory(run_dir)
    if not ok:
        raise ValueError(f"Run directory failed Stage A validation ({run_dir}): {errs}")

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    turns = _read_jsonl(run_dir / "turns.jsonl")
    decisions = _read_jsonl(run_dir / "decisions.jsonl")
    grades = _read_jsonl(run_dir / "grades.jsonl")

    q_scores: Dict[str, List[float]] = {}
    init_right = 0
    init_wrong = 0
    repaired = 0
    harmed = 0
    for g in grades:
        qid = str(g.get("question_id", g.get("episode_id")))
        fin = 1.0 if g.get("final_correctness") else 0.0
        ini = 1.0 if g.get("initial_correctness") else 0.0
        q_scores.setdefault(qid, []).append(fin)
        if ini > 0.5:
            init_right += 1
            if fin < 0.5:
                harmed += 1
        else:
            init_wrong += 1
            if fin > 0.5:
                repaired += 1

    per_q_mean = {q: sum(vals) / len(vals) for q, vals in q_scores.items()}

    ep_tokens: Dict[str, int] = {}
    ep_latency: Dict[str, float] = {}
    for t in turns:
        ep = str(t.get("episode_id"))
        ep_tokens[ep] = ep_tokens.get(ep, 0) + int(t.get("tokens_generated", 0))
        ep_latency[ep] = ep_latency.get(ep, 0.0) + float(t.get("time_per_call", 0.0))

    rev_count = sum(1 for d in decisions if d.get("executed_action") == "REVISE_LAST")
    rb_count = sum(1 for d in decisions if str(d.get("executed_action", "")).startswith("ROLLBACK_"))
    rs_count = sum(1 for d in decisions if d.get("executed_action") == "FULL_RESTART")
    trials = max(1, len(grades))

    return {
        "name": run_dir.name,
        "dataset": manifest.get("dataset_source", "unknown"),
        "per_q_mean": per_q_mean,
        "pass_at_1": round(100.0 * sum(per_q_mean.values()) / max(1, len(per_q_mean)), 2),
        "mean_tokens": round(sum(ep_tokens.values()) / trials, 2),
        "p95_time_s": round(_percentile(list(ep_latency.values()), 0.95), 3),
        "trials": len(grades),
        "revisions": rev_count,
        "rollbacks": rb_count,
        "restarts": rs_count,
        "repair_rate": round(repaired / max(1, init_wrong), 4),
        "harm_rate": round(harmed / max(1, init_right), 4),
        "repaired": repaired,
        "harmed": harmed,
    }


def rebuild_tables(
    *,
    run_dirs: List[str],
    comparator_name: Optional[str] = None,
    output_dir: str = "results/tables_clean",
    n_resamples: int = 50000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Builds T2_main_comparison.csv and T3_mechanism_cost.csv from Stage A run directories."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    runs = [_load_run_metrics(Path(d)) for d in run_dirs]
    comp = next((r for r in runs if r["name"] == comparator_name), runs[0])

    t2_rows: List[Dict[str, Any]] = []
    t3_rows: List[Dict[str, Any]] = []
    for r in runs:
        if r["name"] == comp["name"]:
            delta_str, ci_str, mcnemar_p = "—", "—", "—"
        else:
            boot = paired_question_bootstrap(r["per_q_mean"], comp["per_q_mean"], n_resamples=n_resamples, seed=seed)
            b = sum(1 for q in boot_q(r["per_q_mean"], comp["per_q_mean"]) if r["per_q_mean"][q] > 0.5 and comp["per_q_mean"][q] < 0.5)
            c = sum(1 for q in boot_q(r["per_q_mean"], comp["per_q_mean"]) if r["per_q_mean"][q] < 0.5 and comp["per_q_mean"][q] > 0.5)
            delta_str = f"{boot['delta']:+.2f}"
            ci_str = f"[{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}]"
            mcnemar_p = f"{exact_mcnemar_pvalue(b, c):.4f}"

        t2_rows.append({
            "method": r["name"],
            "dataset": r["dataset"],
            "pass_at_1_pct": r["pass_at_1"],
            "delta_vs_comparator_pp": delta_str,
            "ci_95_pp": ci_str,
            "mcnemar_p": mcnemar_p,
            "mean_tokens": r["mean_tokens"],
            "p95_time_s": r["p95_time_s"],
        })
        t3_rows.append({
            "method": r["name"],
            "dataset": r["dataset"],
            "trials": r["trials"],
            "revisions": r["revisions"],
            "rollbacks": r["rollbacks"],
            "restarts": r["restarts"],
            "repaired": r["repaired"],
            "harmed": r["harmed"],
            "repair_rate": r["repair_rate"],
            "harm_rate": r["harm_rate"],
            "mean_tokens": r["mean_tokens"],
        })

    _write_csv(out_path / "T2_main_comparison.csv", t2_rows)
    _write_csv(out_path / "T3_mechanism_cost.csv", t3_rows)
    return {"t2": t2_rows, "t3": t3_rows}


def boot_q(a: Dict[str, float], b: Dict[str, float]) -> List[str]:
    return sorted(set(a.keys()) & set(b.keys()))


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean-room table and bootstrap rebuilder")
    parser.add_argument("--run_dirs", nargs="+", required=True)
    parser.add_argument("--comparator", default=None)
    parser.add_argument("--output_dir", default="results/tables_clean")
    parser.add_argument("--n_resamples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = rebuild_tables(
        run_dirs=args.run_dirs,
        comparator_name=args.comparator,
        output_dir=args.output_dir,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
