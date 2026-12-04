"""Phase 9: CSV tables, SVG/PNG plots, and PHASE9_EVALUATION_REPORT.md generator."""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Any, Dict, List, Tuple


class Phase9ReportGenerator:
    """Generate research tables, SVG plots, and the Phase 9 report from actual JSON outputs."""

    def generate_all(
        self,
        baseline_summary: Dict[str, Any],
        ablation_summary: Dict[str, Any] | None,
        output_dir: str | Path,
        env_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        root = Path(output_dir)
        tables_dir = root / "tables"
        plots_dir = root / "plots"
        tables_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)

        csv_paths = self._write_csv_tables(baseline_summary, ablation_summary, tables_dir)
        plot_paths = self._write_svg_plots(baseline_summary, ablation_summary, plots_dir)
        report_path = self._write_markdown_report(
            baseline_summary, ablation_summary, csv_paths, plot_paths, env_info, root
        )
        return {
            "csv_tables": csv_paths,
            "plots": plot_paths,
            "report_path": report_path,
        }

    def _write_csv_tables(
        self,
        baseline_summary: Dict[str, Any],
        ablation_summary: Dict[str, Any] | None,
        tables_dir: Path,
    ) -> List[str]:
        saved: List[str] = []
        methods_path = tables_dir / "main_baseline_comparison.csv"
        with methods_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "method",
                "num_seeds",
                "pass_at_1_mean",
                "pass_at_1_std",
                "recovery_success_rate_mean",
                "avg_tokens_mean",
                "discarded_token_ratio_mean",
                "full_restart_count_mean",
                "rollback_count_mean",
                "invalid_rollback_rate_mean",
            ])
            for m, stats in baseline_summary.get("methods", {}).items():
                writer.writerow([
                    m,
                    stats["num_seeds"],
                    stats["pass_at_1"]["mean"],
                    stats["pass_at_1"]["std"],
                    stats["recovery_success_rate"]["mean"],
                    stats["avg_tokens_per_problem"]["mean"],
                    stats["avg_discarded_token_ratio"]["mean"],
                    stats["full_restart_count"]["mean"],
                    stats["rollback_count"]["mean"],
                    stats["invalid_rollback_rate"]["mean"],
                ])
        saved.append(str(methods_path))

        if ablation_summary and ablation_summary.get("ablations"):
            abl_path = tables_dir / "ablation_comparison.csv"
            with abl_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([
                    "ablation",
                    "pass_at_1_mean",
                    "pass_at_1_std",
                    "recovery_success_rate_mean",
                    "discarded_token_ratio_mean",
                    "invalid_rollback_rate_mean",
                    "avg_tokens_mean",
                ])
                for name, stats in ablation_summary["ablations"].items():
                    writer.writerow([
                        name,
                        stats["pass_at_1"]["mean"],
                        stats["pass_at_1"]["std"],
                        stats["recovery_success_rate"]["mean"],
                        stats["avg_discarded_token_ratio"]["mean"],
                        stats["invalid_rollback_rate"]["mean"],
                        stats["avg_tokens_per_problem"]["mean"],
                    ])
            saved.append(str(abl_path))

        return saved

    def _write_svg_plots(
        self,
        baseline_summary: Dict[str, Any],
        ablation_summary: Dict[str, Any] | None,
        plots_dir: Path,
    ) -> List[str]:
        saved: List[str] = []
        methods = baseline_summary.get("methods", {})
        if methods:
            names = list(methods.keys())
            saved.append(self._bar_svg(
                plots_dir / "01_accuracy_comparison.svg",
                "Main Benchmark Pass@1 Comparison",
                "Pass@1 (0-1)",
                [(m, float(methods[m]["pass_at_1"]["mean"] or 0.0)) for m in names],
                max_val=1.0,
            ))
            saved.append(self._bar_svg(
                plots_dir / "02_token_cost_comparison.svg",
                "Average Generated Tokens per Problem",
                "Tokens",
                [(m, float(methods[m]["avg_tokens_per_problem"]["mean"] or 0.0)) for m in names],
            ))
            saved.append(self._bar_svg(
                plots_dir / "03_recovery_success_comparison.svg",
                "Recovery Success Rate by Method",
                "Success Rate (0-1)",
                [(m, float(methods[m]["recovery_success_rate"]["mean"] or 0.0)) for m in names],
                max_val=1.0,
            ))
            saved.append(self._bar_svg(
                plots_dir / "04_discarded_token_ratio.svg",
                "Average Discarded-Token Ratio",
                "Discarded Ratio (0-1)",
                [(m, float(methods[m]["avg_discarded_token_ratio"]["mean"] or 0.0)) for m in names],
                max_val=1.0,
            ))
            saved.append(self._bar_svg(
                plots_dir / "05_restart_vs_rollback.svg",
                "Selective Rollbacks Executed per Seed",
                "Rollback Count",
                [(m, float(methods[m]["rollback_count"]["mean"] or 0.0)) for m in names],
            ))

        if ablation_summary and ablation_summary.get("ablations"):
            abls = ablation_summary["ablations"]
            saved.append(self._bar_svg(
                plots_dir / "06_ablation_pass_at_1.svg",
                "Phase 9 Ablation Study: Pass@1",
                "Pass@1 (0-1)",
                [(k, float(abls[k]["pass_at_1"]["mean"] or 0.0)) for k in abls],
                max_val=1.0,
            ))
            saved.append(self._bar_svg(
                plots_dir / "07_ablation_discarded_ratio.svg",
                "Phase 9 Ablation Study: Discarded Token Ratio",
                "Discarded Ratio (0-1)",
                [(k, float(abls[k]["avg_discarded_token_ratio"]["mean"] or 0.0)) for k in abls],
                max_val=1.0,
            ))
        return saved

    @staticmethod
    def _bar_svg(
        path: Path,
        title: str,
        y_label: str,
        items: List[Tuple[str, float]],
        max_val: float | None = None,
    ) -> str:
        width = max(640, 110 * len(items) + 120)
        height = 360
        margin_l, margin_r, margin_t, margin_b = 70, 30, 50, 95
        plot_w = width - margin_l - margin_r
        plot_h = height - margin_t - margin_b

        peak = max_val if max_val is not None else max([v for _, v in items] + [1.0])
        if peak <= 0:
            peak = 1.0

        bars: List[str] = []
        bar_slot = plot_w / max(1, len(items))
        bar_w = min(56.0, bar_slot * 0.6)
        for idx, (label, val) in enumerate(items):
            cx = margin_l + idx * bar_slot + bar_slot / 2.0
            bh = (val / peak) * plot_h
            x = cx - bar_w / 2.0
            y = margin_t + plot_h - bh
            bars.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'fill="#2b6cb0" rx="3" />'
            )
            bars.append(
                f'<text x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
                f'font-size="11" fill="#1a202c">{val:.3f}</text>'
            )
            bars.append(
                f'<text x="{cx:.1f}" y="{margin_t + plot_h + 18:.1f}" text-anchor="end" '
                f'transform="rotate(-25 {cx:.1f} {margin_t + plot_h + 18:.1f})" '
                f'font-size="11" fill="#2d3748">{html.escape(label)}</text>'
            )

        svg = "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
            '<rect width="100%" height="100%" fill="#ffffff" />',
            f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="bold" fill="#1a202c">{html.escape(title)}</text>',
            f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#4a5568" />',
            f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{width - margin_r}" y2="{margin_t + plot_h}" stroke="#4a5568" />',
            f'<text x="18" y="{margin_t + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {margin_t + plot_h / 2:.1f})" font-size="12" fill="#4a5568">{html.escape(y_label)}</text>',
            *bars,
            "</svg>",
        ])
        path.write_text(svg, encoding="utf-8")
        return str(path)

    def _write_markdown_report(
        self,
        baseline_summary: Dict[str, Any],
        ablation_summary: Dict[str, Any] | None,
        csv_paths: List[str],
        plot_paths: List[str],
        env_info: Dict[str, Any],
        root: Path,
    ) -> str:
        lines = [
            "# Phase 9 Evaluation Report: ReTrace-MAMR",
            "",
            "## A. Experimental Setup",
            f"- **Dataset:** `{baseline_summary.get('dataset')}` ({baseline_summary.get('num_problems')} problems)",
            f"- **Base Model:** `{baseline_summary.get('model_name')}` (`backend={baseline_summary.get('backend')}`)",
            f"- **Seeds:** `{baseline_summary.get('seeds')}`",
            f"- **Learned Controller Status:** `{baseline_summary.get('learned_controller_status')}`",
            f"- **Environment:** `{env_info}`",
            "",
            "## B. Main Baseline & Controller Results",
            "| Method | Pass@1 (Mean ± Std) | Recovery Success | Avg Tokens | Discarded Ratio | Full Restarts | Rollbacks | Invalid Rollback Rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for method, stats in baseline_summary.get("methods", {}).items():
            p1 = stats["pass_at_1"]
            rs = stats["recovery_success_rate"]
            tok = stats["avg_tokens_per_problem"]
            dr = stats["avg_discarded_token_ratio"]
            fr = stats["full_restart_count"]
            rb = stats["rollback_count"]
            ir = stats["invalid_rollback_rate"]
            lines.append(
                f"| `{method}` | {p1['mean']} ± {p1['std']} | {rs['mean']} | {tok['mean']} | {dr['mean']} | {fr['mean']} | {rb['mean']} | {ir['mean']} |"
            )

        incomplete = baseline_summary.get("incomplete_methods") or {}
        if incomplete:
            lines.extend(["", "### Incomplete / Not Evaluated Methods"])
            for m, reason in incomplete.items():
                lines.append(f"- **`{m}`:** {reason}")

        if ablation_summary and ablation_summary.get("ablations"):
            lines.extend([
                "",
                "## C. Ablation Results",
                "| Ablation | Pass@1 (Mean ± Std) | Recovery Success | Discarded Ratio | Invalid Rollback Rate | Avg Tokens |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for name, st in ablation_summary["ablations"].items():
                lines.append(
                    f"| `{name}` | {st['pass_at_1']['mean']} ± {st['pass_at_1']['std']} | "
                    f"{st['recovery_success_rate']['mean']} | {st['avg_discarded_token_ratio']['mean']} | "
                    f"{st['invalid_rollback_rate']['mean']} | {st['avg_tokens_per_problem']['mean']} |"
                )

        lines.extend([
            "",
            "## D. Statistical Analysis",
            f"```json\n{baseline_summary.get('paired_tests', {})}\n```",
            "",
            "## E. Generated Artifacts",
            "### Tables",
            *[f"- `{p}`" for p in csv_paths],
            "### Plots",
            *[f"- `{p}`" for p in plot_paths],
            "",
            "## F. Limitations & Research Integrity Notes",
            "- All metrics above are computed directly from raw JSON experiment records in `results/phase9/raw/`.",
            "- Any method whose required Phase 8 checkpoint was missing is explicitly marked `NOT EVALUATED`.",
            "- Mock-backend smoke runs test pipeline integrity only and must not be reported as `Qwen2.5-3B-Instruct` benchmark performance.",
        ])

        report_path = root / "PHASE9_EVALUATION_REPORT.md"
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(report_path)
