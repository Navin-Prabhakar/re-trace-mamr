"""Reproducible analyzer for Stage C (500q + pooled 700q) and Stage D strict-4k matrix.

Reads local Stage B/C/D JSONL directories and emits:
  1. `results/stage_d_matrix_summary.json` (all exact stats, 3x3 transitions, CIs, McNemar p)
  2. `paper/tables/stage_d_strict4k.tex` (auto-generated IEEEtran table body)
  3. `paper/tables/stage_c_branches.tex` (auto-generated Stage C + pooled 700q table)
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.rebuild_paper_tables import exact_mcnemar_pvalue, paired_question_bootstrap

BRANCH_ACTIONS = ("STOP", "CONTINUE", "REVISE_LAST", "ROLLBACK_1", "FULL_RESTART")

STAGE_D_SPECS: List[Tuple[str, str, str, str]] = [
    ("m0_direct", "M0 Direct", "m0_direct_s42_p*", "strict 4k"),
    ("m1_stop", "M1 Stop", "m1_stop_s42_p*", "strict 4k"),
    ("m2_cont", "M2 Continue-Only", "m2_cont_s42_p*", "strict 4k"),
    ("m4_cap4k", "M4 Matched Reset", "m4_cap4k_s42_p*", "strict 4k"),
    ("heur_cap4k", "Heuristic ReTrace", "heur_cap4k_s42_p*", "strict 4k"),
    ("budget_aware", "Budget-Aware ReTrace", "budget_aware_s42_p*", "strict 4k"),
    ("m7_v1_20f", "M7v1 (20f skew)", "m7_retrace_s42_p*", "strict 4k"),
    ("m7_v2_p6", "M7v2 (parity6)", "m7_p6_s42_p*", "strict 4k"),
    ("m4_precap", "M4 Matched (pre-cap)", "m4_matched_reset_s42_p*", "pre-cap"),
    ("heur_precap", "Heuristic (pre-cap)", "heuristic_s42_p*", "pre-cap"),
]

GSM8K_SPECS: List[Tuple[str, str, str, str]] = [
    ("m1_stop", "M1 Stop", "m1_stop_s42_p*", "strict 4k"),
    ("m2_cont", "M2 Continue-Only", "continue_only_s42_p*", "strict 4k"),
    ("m4_match", "M4 Matched Reset", "m4_matched_reset_s42_p*", "strict 4k"),
    ("heuristic", "Heuristic ReTrace", "heuristic_s42_p*", "strict 4k"),
    ("budget_aware", "Budget-Aware ReTrace", "budget_aware_s42_p*", "strict 4k"),
]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _pctile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return float(s[idx])


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return r"< 10^{-4}"
    return f"= {p:.4f}"


def summarize_branches(paths: List[Path], label: str) -> Dict[str, Any]:
    rows = [r for p in paths for r in _read_jsonl(p)]
    if not rows:
        return {}
    by_a: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_a[str(r["branch_action"])].append(r)

    rb_qs = {f"{r['question_id']}:{r['parent_state']}" for r in by_a.get("ROLLBACK_1", [])}
    out_all: Dict[str, Any] = {}
    out_elg: Dict[str, Any] = {}

    for bucket, pred in ((out_all, lambda r: True), (out_elg, lambda r: f"{r['question_id']}:{r['parent_state']}" in rb_qs)):
        for a in BRANCH_ACTIONS:
            rs = [r for r in by_a.get(a, []) if pred(r)]
            if not rs:
                continue
            n = len(rs)
            wrong = [r for r in rs if not r.get("prefix_correct")]
            right = [r for r in rs if r.get("prefix_correct")]
            rep = sum(1 for r in wrong if float(r.get("offline_score", 0.0)) > 0.5)
            harm = sum(1 for r in right if float(r.get("offline_score", 0.0)) < 0.5)
            bucket[a] = {
                "n": n,
                "n_q": len({f"{r['question_id']}:{r['parent_state']}" for r in rs}),
                "acc_pct": round(100.0 * sum(float(r.get("offline_score", 0.0)) for r in rs) / n, 2),
                "mean_utility": round(sum(float(r.get("utility", 0.0)) for r in rs) / n, 4),
                "mean_gain_over_stop": round(sum(float(r.get("gain_over_stop", 0.0)) for r in rs) / n, 4),
                "mean_extra_tokens": round(sum(float(r.get("incremental_tokens", 0.0)) for r in rs) / n, 1),
                "repairs": rep,
                "wrong_den": len(wrong),
                "harms": harm,
                "right_den": len(right),
            }

    return {
        "label": label,
        "total_rows": len(rows),
        "unique_questions": len({str(r["question_id"]) for r in rows}),
        "rb_eligible_states": len(rb_qs),
        "all": out_all,
        "eligible": out_elg,
    }


def analyze_stage_d(
    stage_d_dir: Path,
    specs: List[Tuple[str, str, str, str]] = STAGE_D_SPECS,
    pairs_to_run: Optional[List[Tuple[str, str]]] = None,
    expected_n: int = 500,
    n_resamples: int = 50000,
    seed: int = 42,
) -> Dict[str, Any]:
    methods: List[Dict[str, Any]] = []
    scores: Dict[str, Dict[str, float]] = {}

    for key, label, pattern, cap_label in specs:
        g_files = sorted(stage_d_dir.glob(f"{pattern}/grades.jsonl"))
        t_files = sorted(stage_d_dir.glob(f"{pattern}/turns.jsonl"))
        d_files = sorted(stage_d_dir.glob(f"{pattern}/decisions.jsonl"))
        if not g_files:
            continue
        grades = [r for p in g_files for r in _read_jsonl(p)]
        turns = [r for p in t_files for r in _read_jsonl(p)]
        decs = [r for p in d_files for r in _read_jsonl(p)]

        scores[key] = {str(g["question_id"]): (1.0 if g.get("final_correctness") else 0.0) for g in grades}
        ep_tok: Counter[str] = Counter()
        ep_lat: Counter[str] = Counter()
        t1_cands: Dict[str, Any] = {}
        for t in turns:
            ep = str(t["episode_id"])
            ep_tok[ep] += int(t.get("tokens_generated", 0))
            ep_lat[ep] += float(t.get("time_per_call", 0.0))
            if int(t.get("turn_id", 0)) == 1:
                t1_cands[ep] = t.get("candidate")

        tr: Counter[str] = Counter()
        for g in grades:
            ep = str(g["episode_id"])
            c1 = t1_cands.get(ep)
            t1 = "C" if g.get("initial_correctness") else ("M" if c1 in (None, "") else "W")
            fn = "C" if g.get("final_correctness") else ("M" if g.get("extracted_answer") in (None, "") else "W")
            tr[f"{t1}->{fn}"] += 1

        n = len(grades)
        hits = int(sum(scores[key].values()))
        rep = sum(1 for g in grades if not g.get("initial_correctness") and g.get("final_correctness"))
        harm = sum(1 for g in grades if g.get("initial_correctness") and not g.get("final_correctness"))
        to_cnt = sum(1 for g in grades if g.get("timeout"))
        toks = [float(v) for v in ep_tok.values()]
        lats = [float(v) for v in ep_lat.values()]
        acts = Counter(str(d.get("executed_action", "")) for d in decs)
        elig_dec = sum(1 for d in decs if d.get("eligible_checkpoint_ids"))
        over_4k = sum(1 for v in toks if v > 4096)

        methods.append({
            "key": key,
            "label": label,
            "cap": cap_label,
            "n": n,
            "hits": hits,
            "pass_at_1_pct": round(100.0 * hits / max(1, n), 2),
            "mean_tokens": round(sum(toks) / max(1, n), 1),
            "p50_tokens": int(round(_pctile(toks, 0.50))),
            "p95_tokens": int(round(_pctile(toks, 0.95))),
            "max_tokens": int(max(toks)) if toks else 0,
            "over_4096": over_4k,
            "total_tokens": int(sum(toks)),
            "p50_lat_s": round(_pctile(lats, 0.50), 1),
            "p95_lat_s": round(_pctile(lats, 0.95), 1),
            "gpu_hours": round(sum(lats) / 3600.0, 2),
            "mean_turns": round(len(turns) / max(1, n), 2),
            "timeouts": to_cnt,
            "eligible_decisions": elig_dec,
            "total_decisions": len(decs),
            "repairs": rep,
            "harms": harm,
            "actions": dict(acts),
            "transitions": dict(sorted(tr.items())),
        })

    if pairs_to_run is None:
        pairs_to_run = [
            ("m1_stop", "m0_direct"),
            ("m2_cont", "m0_direct"),
            ("m2_cont", "m1_stop"),
            ("m4_cap4k", "m1_stop"),
            ("heur_cap4k", "m1_stop"),
            ("m7_v1_20f", "m1_stop"),
            ("m7_v2_p6", "m1_stop"),
            ("heur_cap4k", "m4_cap4k"),
            ("m2_cont", "heur_cap4k"),
            ("m2_cont", "m4_cap4k"),
            ("m2_cont", "m7_v2_p6"),
            ("m7_v1_20f", "m7_v2_p6"),
            ("budget_aware", "heur_cap4k"),
            ("budget_aware", "m4_cap4k"),
            ("budget_aware", "m1_stop"),
            ("m2_cont", "budget_aware"),
        ]
    paired: List[Dict[str, Any]] = []
    for a, b in pairs_to_run:
        if a in scores and b in scores and len(scores[a]) == expected_n and len(scores[b]) == expected_n:
            boot = paired_question_bootstrap(scores[a], scores[b], n_resamples=n_resamples, seed=seed)
            qids = sorted(set(scores[a]) & set(scores[b]))
            w = sum(1 for q in qids if scores[a][q] > 0.5 and scores[b][q] < 0.5)
            l = sum(1 for q in qids if scores[a][q] < 0.5 and scores[b][q] > 0.5)
            p = exact_mcnemar_pvalue(w, l)
            paired.append({
                "a": a,
                "b": b,
                "delta_pp": boot["delta"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "wins": w,
                "losses": l,
                "ties": len(qids) - w - l,
                "mcnemar_p": p,
            })

    return {"methods": methods, "paired": paired, "_scores": scores}


def emit_stage_d_tex(data: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated by scripts/analyze_stage_d_matrix.py — do not edit by hand.",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"\toprule",
        r"Method & Cap & Hits/$N$ & Pass@1 & Mean Tok. & p50/p95 Tok. & Max ($>$4k) & TO & GPU-h & Rep / Harm & Cont / Rev / RB1 / RS \\",
        r"\midrule",
    ]
    for m in data["methods"]:
        a = m["actions"]
        lines.append(
            f"{m['label']} & {m['cap']} & {m['hits']}/{m['n']} & {m['pass_at_1_pct']:.2f}\\% "
            f"& {m['mean_tokens']:.1f} & {m['p50_tokens']}/{m['p95_tokens']} "
            f"& {m['max_tokens']} ({m['over_4096']}) & {m['timeouts']} & {m['gpu_hours']:.2f} "
            f"& {m['repairs']} / {m['harms']} "
            f"& {a.get('CONTINUE',0)} / {a.get('REVISE_LAST',0)} / {a.get('ROLLBACK_1',0)} / {a.get('FULL_RESTART',0)} \\\\"
        )
    if data["paired"]:
        n_q = data["methods"][0]["n"] if data["methods"] else 0
        lines.append(r"\midrule")
        lines.append(
            f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{Paired contrasts ($N={n_q:,}$, $50{{,}}000$ question-level bootstrap resamples; exact two-sided McNemar $p$):}}}} \\\\"
        )
        for p in data["paired"]:
            a_tex = p["a"].replace("_", r"\_")
            b_tex = p["b"].replace("_", r"\_")
            lines.append(
                f"\\multicolumn{{11}}{{@{{}}l}}{{\\quad \\texttt{{{a_tex}}} vs.\\ \\texttt{{{b_tex}}}: "
                f"$\\Delta = {p['delta_pp']:+.2f}$~pp $[{p['ci_low']:+.2f}, {p['ci_high']:+.2f}]$, "
                f"W/L $= {p['wins']}/{p['losses']}$, ties $= {p['ties']}$, $p {_fmt_p(p['mcnemar_p'])}$}} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}%", "}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_branch_tex(sections: List[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated by scripts/analyze_stage_d_matrix.py — do not edit by hand.",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Action & $N_q$ (Rows) & Acc.\ (\%) & Utility $U$ & $\Delta U$ vs.\ STOP & Extra Tok. & Repair / Harm \\",
        r"\midrule",
    ]
    for sec in sections:
        if not sec:
            continue
        lbl_tex = sec["label"].replace("_", r"\_")
        lines.append(
            f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{lbl_tex} ($N={sec['unique_questions']}$, {sec['total_rows']:,} branches; all states)}}}} \\\\"
        )
        for a in BRANCH_ACTIONS:
            st = sec["all"].get(a)
            if not st or a == "ROLLBACK_1":
                continue
            a_tex = a.replace("_", r"\_")
            lines.append(
                f"\\textsc{{{a_tex}}} & {st['n_q']} ({st['n']}) & {st['acc_pct']:.2f}\\% "
                f"& {st['mean_utility']:.4f} & ${st['mean_gain_over_stop']:+.4f}$ & {st['mean_extra_tokens']:.1f} "
                f"& {st['repairs']}/{st['wrong_den']} / {st['harms']}/{st['right_den']} \\\\"
            )
        lines.append(
            f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{lbl_tex} — matched \\textsc{{ROLLBACK\\_1}}-eligible subset ($n={sec['rb_eligible_states']}$)}}}} \\\\"
        )
        for a in BRANCH_ACTIONS:
            st = sec["eligible"].get(a)
            if not st:
                continue
            a_tex = a.replace("_", r"\_")
            lines.append(
                f"\\textsc{{{a_tex}}} & {st['n_q']} ({st['n']}) & {st['acc_pct']:.2f}\\% "
                f"& {st['mean_utility']:.4f} & ${st['mean_gain_over_stop']:+.4f}$ & {st['mean_extra_tokens']:.1f} "
                f"& {st['repairs']}/{st['wrong_den']} / {st['harms']}/{st['right_den']} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}%", "}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = PROJECT_ROOT
    stage_b = summarize_branches([root / "results/stage_b_dev200/branches.jsonl"], "Stage B dev_200")
    stage_c = summarize_branches([root / "results/stage_c_train500/branches.jsonl"], "Stage C train500")
    pooled = summarize_branches(
        [root / "results/stage_b_dev200/branches.jsonl", root / "results/stage_c_train500/branches.jsonl"],
        "Pooled dev_200 + train500",
    )
    stage_d = analyze_stage_d(root / "results/stage_d")
    math_scores = stage_d.pop("_scores", {})

    gsm8k = analyze_stage_d(
        root / "results/stage_d_gsm8k",
        specs=GSM8K_SPECS,
        pairs_to_run=[
            ("heuristic", "m1_stop"),
            ("heuristic", "m2_cont"),
            ("heuristic", "m4_match"),
            ("m4_match", "m1_stop"),
            ("m2_cont", "m1_stop"),
            ("m4_match", "m2_cont"),
            ("budget_aware", "m1_stop"),
            ("budget_aware", "m2_cont"),
            ("budget_aware", "m4_match"),
            ("budget_aware", "heuristic"),
        ],
        expected_n=1319,
    )
    gsm_scores = gsm8k.pop("_scores", {})

    # Pooled N=1,819 matched-trigger ROLLBACK_1 vs FULL_RESTART contrast (strict 4k)
    pooled_rb_rs: Dict[str, Any] = {}
    if "heur_cap4k" in math_scores and "m4_cap4k" in math_scores and "heuristic" in gsm_scores and "m4_match" in gsm_scores:
        pool_h = {f"m:{k}": v for k, v in math_scores["heur_cap4k"].items()}
        pool_h.update({f"g:{k}": v for k, v in gsm_scores["heuristic"].items()})
        pool_m = {f"m:{k}": v for k, v in math_scores["m4_cap4k"].items()}
        pool_m.update({f"g:{k}": v for k, v in gsm_scores["m4_match"].items()})
        boot = paired_question_bootstrap(pool_h, pool_m, n_resamples=50000, seed=42)
        qids = sorted(set(pool_h) & set(pool_m))
        w = sum(1 for q in qids if pool_h[q] > 0.5 and pool_m[q] < 0.5)
        l = sum(1 for q in qids if pool_h[q] < 0.5 and pool_m[q] > 0.5)
        pooled_rb_rs = {
            "n_questions": len(qids),
            "delta_pp": boot["delta"],
            "ci_low": boot["ci_low"],
            "ci_high": boot["ci_high"],
            "wins": w,
            "losses": l,
            "ties": len(qids) - w - l,
            "mcnemar_p": exact_mcnemar_pvalue(w, l),
        }

    # Seed-123 MATH-500 replication (M2 Continue-Only vs Budget-Aware ReTrace)
    s123 = analyze_stage_d(
        root / "results/stage_d",
        specs=[
            ("m2_cont_s123", "M2 Continue-Only (s123)", "m2_cont_s123_p*", "strict 4k"),
            ("budget_aware_s123", "Budget-Aware ReTrace (s123)", "budget_aware_s123_p*", "strict 4k"),
        ],
        pairs_to_run=[("m2_cont_s123", "budget_aware_s123")],
        expected_n=500,
    )
    s123.pop("_scores", None)

    payload = {
        "stage_b_dev200": stage_b,
        "stage_c_train500": stage_c,
        "pooled_700": pooled,
        "stage_d": stage_d,
        "stage_d_s123": s123,
        "stage_d_gsm8k": gsm8k,
        "pooled_heur_vs_m4_1819": pooled_rb_rs,
    }
    out_json = root / "results/stage_d_matrix_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    emit_stage_d_tex(stage_d, root / "paper/tables/stage_d_strict4k.tex")
    emit_stage_d_tex(gsm8k, root / "paper/tables/stage_d_gsm8k.tex")
    emit_branch_tex([s for s in (stage_b, stage_c, pooled) if s], root / "paper/tables/stage_c_branches.tex")
    print(f"Wrote {out_json}, stage_d_strict4k.tex, stage_d_gsm8k.tex, stage_c_branches.tex")
    print(f"MATH-500 methods: {[m['key'] + '(' + str(m['n']) + ')' for m in stage_d['methods']]}")
    print(f"MATH-500 s123   : {[m['key'] + '(' + str(m['n']) + ')' for m in s123['methods']]}")
    print(f"GSM8K methods   : {[m['key'] + '(' + str(m['n']) + ')' for m in gsm8k['methods']]}")
    print(f"Pooled N=1819 Heur vs M4: {pooled_rb_rs}")


if __name__ == "__main__":
    main()
