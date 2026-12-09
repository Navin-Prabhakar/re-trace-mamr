"""Phase 8: Loader for validated Phase 7 problem-grouped splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


class Phase7SplitDatasetLoader:
    """Loads Phase 7 train/validation/test JSONL splits without modifying source files."""

    def load_splits(
        self,
        splits_dir: str | Path,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], str]:
        root = Path(splits_dir)
        splits: Dict[str, List[Dict[str, Any]]] = {
            "train": [],
            "validation": [],
            "test": [],
        }
        hasher = hashlib.sha256()

        for split_name in ("train", "validation", "test"):
            path = root / f"{split_name}.jsonl"
            if not path.exists():
                continue
            raw_bytes = path.read_bytes()
            hasher.update(split_name.encode("utf-8"))
            hasher.update(raw_bytes)
            for line in raw_bytes.decode("utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                label = row.get("retrospective_label")
                if label in ("AMBIGUOUS", "UNLABELED"):
                    continue
                splits[split_name].append(row)

        return splits, hasher.hexdigest()[:16]
