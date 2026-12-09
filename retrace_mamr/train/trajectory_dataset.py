"""Phase 7: Recovery trajectory ingestion, validation, feature extraction, and dataset export."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from retrace_mamr.train.label_generation import (
    RetrospectiveLabelGenerator,
    RetrospectiveLabelResult,
)
from retrace_mamr.train.label_validation import (
    FORBIDDEN_LEAKAGE_KEYS,
    LabelQualityValidator,
)


FEATURE_SCHEMA: Dict[str, str] = {
    "turn_index": "int",
    "max_turns": "int_or_none",
    "remaining_turns": "int_or_none",
    "disagreement_score": "float_or_none",
    "causal_influence": "float_or_none",
    "checkpoint_verification_status": "str",
    "checkpoint_eligibility": "bool",
    "checkpoint_confidence": "float_or_none",
    "eligible_checkpoint_count": "int",
    "eligible_depths_mask_1": "int",
    "eligible_depths_mask_2": "int",
    "eligible_depths_mask_3": "int",
    "latest_checkpoint_age": "int_or_none",
    "answer_stability": "float_or_none",
    "recent_error_flag": "bool",
    "revision_count": "int",
    "restart_count": "int",
    "has_valid_answer": "float",
    "token_usage_before_action": "int_or_none",
    "checkpoint_token_savings_estimate": "int_or_none",
}


@dataclass
class TrajectoryIngestionReport:
    """Summary of raw Phase 6 log ingestion."""

    source_files: List[str] = field(default_factory=list)
    total_trajectories: int = 0
    total_events: int = 0
    malformed_lines: int = 0
    duplicate_events: int = 0
    warnings: List[str] = field(default_factory=list)


class Phase6LogIngestor:
    """Ingest actual Phase 6 evaluation JSON files and recovery_events.jsonl logs."""

    def ingest_directory(
        self,
        log_dir: str | Path,
    ) -> Tuple[List[Dict[str, Any]], TrajectoryIngestionReport]:
        """Load Phase 6 trajectories from eval JSONs and/or recovery_events.jsonl."""
        root = Path(log_dir)
        report = TrajectoryIngestionReport()
        if not root.exists():
            report.warnings.append(f"Log directory does not exist: {root}")
            return [], report

        trajectories_by_id: Dict[str, Dict[str, Any]] = {}
        seen_event_keys: set[Tuple[Any, ...]] = set()

        eval_files = sorted(root.glob("phase6_*.json"))
        for eval_path in eval_files:
            report.source_files.append(str(eval_path))
            try:
                payload = json.loads(eval_path.read_text(encoding="utf-8"))
            except Exception as exc:
                report.warnings.append(f"Failed to parse {eval_path.name}: {exc}")
                continue

            baseline_mode = payload.get("baseline_mode")
            k_window = payload.get("k")
            for item in payload.get("results", []):
                if not isinstance(item, dict):
                    continue
                prob_id = str(item.get("id", ""))
                raw_events = item.get("recovery_events")
                first_ev_tid = (
                    raw_events[0].get("trajectory_id")
                    if isinstance(raw_events, list)
                    and raw_events
                    and isinstance(raw_events[0], dict)
                    else None
                )
                traj_id = str(
                    item.get("trajectory_id")
                    or first_ev_tid
                    or f"{eval_path.stem}::p{prob_id}"
                )
                steps = self._steps_from_eval_item(item, traj_id, eval_path.name)
                trajectories_by_id[traj_id] = {
                    "trajectory_id": traj_id,
                    "problem_id": prob_id,
                    "dataset_source": item.get("dataset_source") or eval_path.stem,
                    "baseline_mode": item.get("baseline_mode") or baseline_mode,
                    "k": k_window,
                    "is_final_correct": item.get("is_correct"),
                    "turns_executed": item.get("turns_executed"),
                    "total_tokens": item.get("total_tokens"),
                    "discarded_tokens": item.get("discarded_tokens"),
                    "recovery_action_count": item.get("recovery_action_count"),
                    "restart_count": item.get("restart_count"),
                    "source_file": str(eval_path),
                    "steps": steps,
                }
                report.total_events += len(steps)
                for st in steps:
                    seen_event_keys.add(
                        (traj_id, st.get("turn_id"), st.get("action"), st.get("timestamp"))
                    )

        events_path = root / "recovery_events.jsonl"
        if events_path.exists():
            report.source_files.append(str(events_path))
            grouped_events: Dict[str, List[Dict[str, Any]]] = {}
            with events_path.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError as exc:
                        report.malformed_lines += 1
                        report.warnings.append(
                            f"Malformed JSONL at {events_path.name}:{line_no}: {exc}"
                        )
                        continue
                    if not isinstance(event, dict):
                        report.malformed_lines += 1
                        continue
                    traj_id = str(
                        event.get("trajectory_id")
                        or f"events::p{event.get('problem_id', 'unknown')}"
                    )
                    key = (
                        traj_id,
                        event.get("turn_id"),
                        event.get("action"),
                        event.get("timestamp"),
                    )
                    if key in seen_event_keys:
                        report.duplicate_events += 1
                        continue
                    seen_event_keys.add(key)
                    grouped_events.setdefault(traj_id, []).append(event)

            for traj_id, events in grouped_events.items():
                events.sort(key=lambda e: int(e.get("turn_id") or 0))
                if traj_id in trajectories_by_id:
                    trajectories_by_id[traj_id]["steps"].extend(
                        self._normalize_event(e, str(events_path)) for e in events
                    )
                else:
                    first = events[0]
                    trajectories_by_id[traj_id] = {
                        "trajectory_id": traj_id,
                        "problem_id": str(first.get("problem_id", "")),
                        "dataset_source": first.get("dataset_source") or "recovery_events",
                        "baseline_mode": first.get("baseline_mode") or "heuristic",
                        "k": first.get("k"),
                        "is_final_correct": first.get("is_final_correct"),
                        "turns_executed": len(events),
                        "total_tokens": None,
                        "discarded_tokens": sum(
                            int(e.get("discarded_token_count") or 0) for e in events
                        ),
                        "recovery_action_count": len(events),
                        "restart_count": max(
                            (int(e.get("restart_count") or 0) for e in events),
                            default=0,
                        ),
                        "source_file": str(events_path),
                        "steps": [
                            self._normalize_event(e, str(events_path)) for e in events
                        ],
                    }
                report.total_events += len(events)

        trajectories = list(trajectories_by_id.values())
        report.total_trajectories = len(trajectories)
        return trajectories, report

    def _steps_from_eval_item(
        self,
        item: Dict[str, Any],
        traj_id: str,
        source_name: str,
    ) -> List[Dict[str, Any]]:
        events = item.get("recovery_events")
        if isinstance(events, list) and events:
            return [self._normalize_event(e, source_name, traj_id) for e in events]

        turn_history = item.get("turn_history") or []
        steps: List[Dict[str, Any]] = []
        for idx, turn in enumerate(turn_history, start=1):
            if not isinstance(turn, dict):
                continue
            t_id = int(turn.get("turn") or idx)
            steps.append(
                {
                    "problem_id": str(item.get("id", "")),
                    "trajectory_id": traj_id,
                    "turn_id": t_id,
                    "action": turn.get("action") or "CONTINUE",
                    "rollback_depth": turn.get("rollback_depth"),
                    "checkpoint_id": turn.get("checkpoint_id"),
                    "checkpoint_verification_status": turn.get(
                        "verification_status", "NOT_CHECKED"
                    ),
                    "checkpoint_eligibility": bool(turn.get("eligible", False)),
                    "features": turn.get("features") or {},
                    "decision_reason": turn.get("decision_reason") or "",
                    "execution_status": turn.get("execution_status") or "UNKNOWN",
                    "extracted_answer": turn.get("extracted_answer"),
                    "timestamp": turn.get("timestamp"),
                    "source_file": source_name,
                }
            )
        return steps

    def _normalize_event(
        self,
        event: Dict[str, Any],
        source_name: str,
        fallback_traj_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        normalized = dict(event)
        if not normalized.get("trajectory_id") and fallback_traj_id:
            normalized["trajectory_id"] = fallback_traj_id
        normalized.setdefault("features", {})
        normalized.setdefault("source_file", source_name)
        return normalized


class TrajectoryValidator:
    """Validate ingested trajectories into VALID, PARTIALLY_VALID, or INVALID."""

    def validate(self, trajectory: Dict[str, Any]) -> Tuple[str, List[str]]:
        reasons: List[str] = []
        problem_id = str(trajectory.get("problem_id") or "").strip()
        traj_id = str(trajectory.get("trajectory_id") or "").strip()
        steps = trajectory.get("steps")

        if not problem_id:
            reasons.append("missing_problem_id")
        if not traj_id:
            reasons.append("missing_trajectory_id")
        if not isinstance(steps, list) or len(steps) == 0:
            reasons.append("empty_steps")

        if reasons:
            return "INVALID", reasons

        turn_ids: List[int] = []
        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                return "INVALID", [f"non_dict_step_at_{idx}"]
            t_id = step.get("turn_id")
            if t_id is None:
                reasons.append(f"missing_turn_id_at_{idx}")
            else:
                turn_ids.append(int(t_id))
            if not step.get("action"):
                reasons.append(f"missing_action_at_step_{idx}")
            exec_status = str(step.get("execution_status") or "")
            if exec_status.startswith("REJECTED"):
                reasons.append(f"rejected_execution_at_turn_{t_id}")

        if len(turn_ids) > 1 and any(
            turn_ids[i] < turn_ids[i - 1] for i in range(1, len(turn_ids))
        ):
            reasons.append("non_monotonic_turn_ids")

        if trajectory.get("is_final_correct") is None:
            reasons.append("missing_final_correctness_outcome")

        if not reasons:
            return "VALID", []
        if "non_monotonic_turn_ids" in reasons and len(steps) == 0:
            return "INVALID", reasons
        return "PARTIALLY_VALID", reasons


class ControllerFeatureSchemaExtractor:
    """Extract outcome-independent controller state features for a step."""

    def extract(
        self,
        step: Dict[str, Any],
        trajectory_steps: List[Dict[str, Any]],
        max_turns: Optional[int] = None,
        eligible_depths: Optional[List[int]] = None,
    ) -> Tuple[Dict[str, Any], List[str]]:
        raw_features = step.get("features") if isinstance(step.get("features"), dict) else {}
        turn_index = int(step.get("turn_id") or raw_features.get("turn_index") or 0)
        remaining = (max_turns - turn_index) if max_turns is not None else None

        depths = list(eligible_depths or raw_features.get("eligible_depths") or [])
        status = str(
            step.get("checkpoint_verification_status")
            or raw_features.get("checkpoint_verification_status")
            or "NOT_CHECKED"
        )
        eligible = bool(
            step.get("checkpoint_eligibility")
            if step.get("checkpoint_eligibility") is not None
            else (status == "PASSED")
        )

        # Compute answer stability strictly from prior/current steps up to this step.
        turn_pos = self._find_step_position(step, trajectory_steps)
        recent_answers = [
            s.get("extracted_answer")
            for s in trajectory_steps[max(0, turn_pos - 2) : turn_pos + 1]
            if s.get("extracted_answer") is not None
        ]
        answer_stability: Optional[float] = None
        if len(recent_answers) >= 2:
            same = sum(1 for a in recent_answers[:-1] if a == recent_answers[-1])
            answer_stability = round(same / (len(recent_answers) - 1), 4)

        latest_age = raw_features.get("latest_checkpoint_age")
        if latest_age is None:
            latest_age = 0 if step.get("checkpoint_id") else None

        tokens_before = step.get("tokens_before_action")
        if tokens_before is None:
            tokens_before = raw_features.get("token_usage_before_action")

        features: Dict[str, Any] = {
            "turn_index": turn_index,
            "max_turns": max_turns,
            "remaining_turns": remaining,
            "disagreement_score": self._to_float_or_none(
                raw_features.get("disagreement_score")
            ),
            "causal_influence": self._to_float_or_none(
                raw_features.get("causal_influence")
            ),
            "checkpoint_verification_status": status,
            "checkpoint_eligibility": eligible,
            "checkpoint_confidence": self._to_float_or_none(
                raw_features.get("checkpoint_confidence")
            ),
            "eligible_checkpoint_count": int(
                raw_features.get("eligible_checkpoint_count")
                if raw_features.get("eligible_checkpoint_count") is not None
                else len(depths)
            ),
            "eligible_depths_mask_1": int(1 in depths),
            "eligible_depths_mask_2": int(2 in depths),
            "eligible_depths_mask_3": int(3 in depths),
            "latest_checkpoint_age": latest_age,
            "answer_stability": answer_stability,
            "recent_error_flag": bool(
                status == "FAILED"
                or str(step.get("execution_status") or "").startswith("REJECTED")
                or bool(raw_features.get("recent_error_flag", False))
            ),
            "revision_count": int(
                step.get("revision_count")
                if step.get("revision_count") is not None
                else raw_features.get("revision_count", 0)
            ),
            "restart_count": int(
                step.get("restart_count")
                if step.get("restart_count") is not None
                else raw_features.get("restart_count", 0)
            ),
            "has_valid_answer": 1.0
            if step.get("extracted_answer") not in (None, "")
            else 0.0,
            "token_usage_before_action": tokens_before,
            "checkpoint_token_savings_estimate": step.get(
                "discarded_token_count",
                raw_features.get("checkpoint_token_savings_estimate"),
            ),
        }

        missing_fields = [k for k, v in features.items() if v is None]
        # Defense-in-depth: guarantee zero forbidden leakage keys exist in features.
        for forbidden in FORBIDDEN_LEAKAGE_KEYS:
            features.pop(forbidden, None)

        return features, missing_fields

    @staticmethod
    def _find_step_position(
        step: Dict[str, Any],
        trajectory_steps: List[Dict[str, Any]],
    ) -> int:
        for idx, item in enumerate(trajectory_steps):
            if item is step or (
                item.get("turn_id") == step.get("turn_id")
                and item.get("action") == step.get("action")
            ):
                return idx
        return len(trajectory_steps) - 1

    @staticmethod
    def _to_float_or_none(val: Any) -> Optional[float]:
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None


@dataclass
class DatasetBuildArtifacts:
    """Result paths and counts from ControllerDatasetBuilder."""

    valid_examples: List[Dict[str, Any]] = field(default_factory=list)
    ambiguous_examples: List[Dict[str, Any]] = field(default_factory=list)
    rejected_examples: List[Dict[str, Any]] = field(default_factory=list)
    validation_summary: Dict[str, int] = field(default_factory=dict)
    jsonl_path: Optional[str] = None
    parquet_path: Optional[str] = None
    ambiguous_path: Optional[str] = None
    rejected_path: Optional[str] = None


class ControllerDatasetBuilder:
    """Build and export the Phase 7 controller dataset from Phase 6 trajectories."""

    def __init__(
        self,
        max_window_k: int = 3,
        max_turns: Optional[int] = None,
    ):
        self.max_window_k = max_window_k
        self.max_turns = max_turns
        self.trajectory_validator = TrajectoryValidator()
        self.feature_extractor = ControllerFeatureSchemaExtractor()
        self.label_generator = RetrospectiveLabelGenerator(max_window_k=max_window_k)
        self.label_validator = LabelQualityValidator(max_window_k=max_window_k)

    def build_dataset(
        self,
        trajectories: Iterable[Dict[str, Any]],
        output_dir: str | Path,
        export_parquet: bool = True,
    ) -> DatasetBuildArtifacts:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        artifacts = DatasetBuildArtifacts(
            validation_summary={"VALID": 0, "PARTIALLY_VALID": 0, "INVALID": 0}
        )

        for traj in trajectories:
            traj_status, traj_reasons = self.trajectory_validator.validate(traj)
            artifacts.validation_summary[traj_status] = (
                artifacts.validation_summary.get(traj_status, 0) + 1
            )
            if traj_status == "INVALID":
                artifacts.rejected_examples.append(
                    {
                        "trajectory_id": traj.get("trajectory_id"),
                        "problem_id": traj.get("problem_id"),
                        "rejection_reasons": traj_reasons,
                        "stage": "trajectory_validation",
                    }
                )
                continue

            steps = traj.get("steps") or []
            is_final_correct = traj.get("is_final_correct")
            eligible_depths = self._infer_eligible_depths(steps)

            for step in steps:
                features, missing_fields = self.feature_extractor.extract(
                    step=step,
                    trajectory_steps=steps,
                    max_turns=self.max_turns,
                    eligible_depths=eligible_depths,
                )
                label_res: RetrospectiveLabelResult = (
                    self.label_generator.generate_label(
                        step_record=step,
                        trajectory_steps=steps,
                        is_final_correct=is_final_correct,
                        eligible_depths=eligible_depths,
                    )
                )
                row = self._assemble_row(
                    traj=traj,
                    traj_status=traj_status,
                    step=step,
                    features=features,
                    missing_fields=missing_fields,
                    eligible_depths=eligible_depths,
                    label_res=label_res,
                )

                if label_res.label_confidence in ("AMBIGUOUS", "UNLABELED") or not label_res.is_usable:
                    artifacts.ambiguous_examples.append(row)
                    continue

                is_ok, issues = self.label_validator.validate_example(row)
                if not is_ok:
                    row["rejection_reasons"] = issues
                    artifacts.rejected_examples.append(row)
                    continue

                artifacts.valid_examples.append(row)

        artifacts.jsonl_path = str(out_root / "controller_dataset.jsonl")
        self._write_jsonl(artifacts.jsonl_path, artifacts.valid_examples)

        artifacts.ambiguous_path = str(out_root / "ambiguous_examples.jsonl")
        self._write_jsonl(artifacts.ambiguous_path, artifacts.ambiguous_examples)

        artifacts.rejected_path = str(out_root / "rejected_labels_audit.jsonl")
        self._write_jsonl(artifacts.rejected_path, artifacts.rejected_examples)

        if export_parquet:
            artifacts.parquet_path = self._try_write_parquet(
                out_root / "controller_dataset.parquet",
                artifacts.valid_examples,
            )

        return artifacts

    def _infer_eligible_depths(self, steps: List[Dict[str, Any]]) -> List[int]:
        depths: List[int] = []
        for idx in range(1, min(self.max_window_k, len(steps)) + 1):
            candidate = steps[-idx]
            status = str(candidate.get("checkpoint_verification_status") or "")
            eligible = candidate.get("checkpoint_eligibility")
            if status == "PASSED" or eligible is True:
                depths.append(idx)
        return depths

    def _assemble_row(
        self,
        traj: Dict[str, Any],
        traj_status: str,
        step: Dict[str, Any],
        features: Dict[str, Any],
        missing_fields: List[str],
        eligible_depths: List[int],
        label_res: RetrospectiveLabelResult,
    ) -> Dict[str, Any]:
        eligible_cp_ids = [
            str(s.get("checkpoint_id"))
            for s in traj.get("steps", [])
            if s.get("checkpoint_id")
            and (
                str(s.get("checkpoint_verification_status") or "") == "PASSED"
                or s.get("checkpoint_eligibility") is True
            )
        ]
        return {
            "example_id": f"{traj.get('trajectory_id')}::t{step.get('turn_id')}",
            "problem_id": str(traj.get("problem_id", "")),
            "trajectory_id": str(traj.get("trajectory_id", "")),
            "dataset_source": traj.get("dataset_source"),
            "baseline_mode": traj.get("baseline_mode"),
            "record_status": traj_status,
            "trajectory_validation_status": traj_status,
            "turn_id": int(step.get("turn_id") or 0),
            "observed_action": str(step.get("action") or ""),
            "retrospective_label": label_res.retrospective_label,
            "label_confidence": label_res.label_confidence,
            "label_reason": label_res.label_reason,
            "label_source": label_res.label_source,
            "available_rollback_depths": list(eligible_depths),
            "eligible_checkpoint_ids": eligible_cp_ids,
            "checkpoint_id": step.get("checkpoint_id"),
            "execution_status": step.get("execution_status"),
            "state_features": features,
            "final_outcome_reference": {"is_correct": traj.get("is_final_correct")},
            "missing_fields": missing_fields,
        }

    @staticmethod
    def _write_jsonl(path: str | Path, rows: List[Dict[str, Any]]) -> None:
        target = Path(path)
        with target.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _try_write_parquet(
        path: Path,
        rows: List[Dict[str, Any]],
    ) -> Optional[str]:
        if not rows:
            return None
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            flat_rows = [
                {
                    **{k: v for k, v in r.items() if k != "state_features"},
                    **r.get("state_features", {}),
                }
                for r in rows
            ]
            table = pa.Table.from_pylist(flat_rows)
            pq.write_table(table, str(path))
            return str(path)
        except Exception:
            return None
