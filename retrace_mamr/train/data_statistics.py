"""Phase 7: Dataset statistics and quality reporting."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from retrace_mamr.train.dataset_split import SplitResult
from retrace_mamr.train.label_validation import FORBIDDEN_LEAKAGE_KEYS
from retrace_mamr.train.trajectory_dataset import (
    DatasetBuildArtifacts,
    FEATURE_SCHEMA,
    TrajectoryIngestionReport,
)


class DatasetStatisticsReporter:
    """Compute and export summary statistics for collected Phase 7 datasets."""

    def build_report(
        self,
        ingestion_report: TrajectoryIngestionReport,
        artifacts: DatasetBuildArtifacts,
        split_result: Optional[SplitResult] = None,
    ) -> Dict[str, Any]:
        valid = artifacts.valid_examples
        all_rows = valid + artifacts.ambiguous_examples

        observed_counts = Counter(
            str(r.get("observed_action") or "UNKNOWN") for r in all_rows
        )
        retro_counts = Counter(
            str(r.get("retrospective_label") or "UNLABELED") for r in valid
        )
        confidence_counts = Counter(
            str(r.get("label_confidence") or r.get("confidence_level") or "UNLABELED")
            for r in all_rows
        )

        missing_rates: Dict[str, float] = {}
        if valid:
            for feat_name in FEATURE_SCHEMA:
                missing_cnt = sum(
                    1
                    for r in valid
                    if (r.get("state_features") or r.get("features") or {}).get(feat_name) is None
                )
                missing_rates[feat_name] = round(missing_cnt / len(valid), 4)

        leakage_hits = 0
        for row in valid:
            feats = row.get("state_features") or row.get("features") or {}
            if any(k in feats for k in FORBIDDEN_LEAKAGE_KEYS):
                leakage_hits += 1

        report: Dict[str, Any] = {
            "ingestion": {
                "source_files": ingestion_report.source_files,
                "total_trajectories": ingestion_report.total_trajectories,
                "total_events": ingestion_report.total_events,
                "malformed_lines": ingestion_report.malformed_lines,
                "duplicate_events": ingestion_report.duplicate_events,
                "warnings": ingestion_report.warnings,
            },
            "trajectory_validation": dict(artifacts.validation_summary),
            "dataset_counts": {
                "valid_examples": len(valid),
                "ambiguous_examples": len(artifacts.ambiguous_examples),
                "rejected_examples": len(artifacts.rejected_examples),
                "unique_problems_in_valid": len(
                    {str(r.get("problem_id")) for r in valid}
                ),
            },
            "observed_action_distribution": dict(sorted(observed_counts.items())),
            "retrospective_label_distribution": dict(sorted(retro_counts.items())),
            "confidence_distribution": dict(sorted(confidence_counts.items())),
            "feature_missingness_rate": missing_rates,
            "leakage_check": {
                "forbidden_keys_found_in_features": leakage_hits,
                "passed": leakage_hits == 0,
            },
            "artifacts": {
                "jsonl_path": artifacts.jsonl_path,
                "parquet_path": artifacts.parquet_path,
                "ambiguous_path": artifacts.ambiguous_path,
                "rejected_path": artifacts.rejected_path,
            },
        }

        if split_result is not None:
            report["splits"] = {
                "problem_counts": dict(split_result.problem_counts),
                "example_counts": dict(split_result.example_counts),
                "zero_problem_overlap": split_result.zero_problem_overlap,
                "zero_trajectory_overlap": split_result.zero_trajectory_overlap,
                "warnings": list(split_result.warnings),
                "saved_paths": dict(split_result.saved_paths),
            }

        return report

    def save_report(
        self,
        report: Dict[str, Any],
        output_path: str | Path,
    ) -> str:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return str(target)

    @staticmethod
    def format_summary(report: Dict[str, Any]) -> str:
        ing = report["ingestion"]
        cnt = report["dataset_counts"]
        lines = [
            "=" * 68,
            "ReTrace-MAMR Phase 7: Controller Data Collection Report",
            "=" * 68,
            f"Source Files         : {len(ing['source_files'])}",
            f"Trajectories Ingested: {ing['total_trajectories']}",
            f"Raw Events Ingested  : {ing['total_events']}",
            f"Valid Examples       : {cnt['valid_examples']}",
            f"Ambiguous Examples   : {cnt['ambiguous_examples']}",
            f"Rejected Examples    : {cnt['rejected_examples']}",
            f"Unique Problems      : {cnt['unique_problems_in_valid']}",
            f"Observed Actions     : {report['observed_action_distribution']}",
            f"Retrospective Labels : {report['retrospective_label_distribution']}",
            f"Confidence Levels    : {report['confidence_distribution']}",
            f"Leakage Check Passed : {report['leakage_check']['passed']}",
        ]
        if "splits" in report:
            sp = report["splits"]
            lines.append(
                f"Splits (examples)    : {sp['example_counts']} "
                f"| zero_problem_overlap={sp['zero_problem_overlap']}"
            )
        lines.append("=" * 68)
        return "\n".join(lines)
