"""Phase 7: Problem-grouped reproducible dataset splitting with zero leakage."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SplitResult:
    """Result of problem-grouped splitting and verification."""

    train: List[Dict[str, Any]] = field(default_factory=list)
    validation: List[Dict[str, Any]] = field(default_factory=list)
    test: List[Dict[str, Any]] = field(default_factory=list)
    problem_counts: Dict[str, int] = field(default_factory=dict)
    example_counts: Dict[str, int] = field(default_factory=dict)
    zero_problem_overlap: bool = True
    zero_trajectory_overlap: bool = True
    warnings: List[str] = field(default_factory=list)
    saved_paths: Dict[str, str] = field(default_factory=dict)


class ProblemGroupedSplitter:
    """Split controller dataset examples by problem_id so no problem leaks across splits."""

    def split(
        self,
        examples: List[Dict[str, Any]],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        output_dir: Optional[str | Path] = None,
    ) -> SplitResult:
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total_ratio:.6f}"
            )
        if min(train_ratio, val_ratio, test_ratio) < 0.0:
            raise ValueError("Split ratios must be non-negative.")

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for row in examples:
            pid = str(row.get("problem_id") or "")
            grouped.setdefault(pid, []).append(row)

        problem_ids = sorted(grouped.keys())
        rng = random.Random(seed)
        rng.shuffle(problem_ids)

        n_problems = len(problem_ids)
        warnings: List[str] = []
        if n_problems < 5:
            warnings.append(
                f"Small dataset warning: only {n_problems} unique problem(s) available; "
                "some splits may be empty."
            )

        n_train, n_val, n_test = self._allocate_counts(
            n_problems, train_ratio, val_ratio, test_ratio
        )

        train_pids = set(problem_ids[:n_train])
        val_pids = set(problem_ids[n_train : n_train + n_val])
        test_pids = set(problem_ids[n_train + n_val : n_train + n_val + n_test])

        train_rows = [r for pid in train_pids for r in grouped[pid]]
        val_rows = [r for pid in val_pids for r in grouped[pid]]
        test_rows = [r for pid in test_pids for r in grouped[pid]]

        zero_prob_overlap = (
            len(train_pids & val_pids) == 0
            and len(train_pids & test_pids) == 0
            and len(val_pids & test_pids) == 0
        )
        train_tids = {str(r.get("trajectory_id")) for r in train_rows}
        val_tids = {str(r.get("trajectory_id")) for r in val_rows}
        test_tids = {str(r.get("trajectory_id")) for r in test_rows}
        zero_traj_overlap = (
            len(train_tids & val_tids) == 0
            and len(train_tids & test_tids) == 0
            and len(val_tids & test_tids) == 0
        )

        result = SplitResult(
            train=train_rows,
            validation=val_rows,
            test=test_rows,
            problem_counts={
                "train": len(train_pids),
                "validation": len(val_pids),
                "test": len(test_pids),
            },
            example_counts={
                "train": len(train_rows),
                "validation": len(val_rows),
                "test": len(test_rows),
            },
            zero_problem_overlap=zero_prob_overlap,
            zero_trajectory_overlap=zero_traj_overlap,
            warnings=warnings,
        )

        if output_dir is not None:
            out_root = Path(output_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            for split_name, split_rows in (
                ("train", train_rows),
                ("validation", val_rows),
                ("test", test_rows),
            ):
                p = out_root / f"{split_name}.jsonl"
                with p.open("w", encoding="utf-8") as fh:
                    for row in split_rows:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                result.saved_paths[split_name] = str(p)

        return result

    @staticmethod
    def _allocate_counts(
        n: int,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
    ) -> Tuple[int, int, int]:
        if n == 0:
            return 0, 0, 0
        raw = [n * train_ratio, n * val_ratio, n * test_ratio]
        counts = [int(x) for x in raw]
        remainder = n - sum(counts)
        # Distribute remainder by largest fractional part, breaking ties toward train.
        order = sorted(
            range(3),
            key=lambda idx: (raw[idx] - counts[idx], -idx),
            reverse=True,
        )
        for idx in order[:remainder]:
            counts[idx] += 1
        return counts[0], counts[1], counts[2]
