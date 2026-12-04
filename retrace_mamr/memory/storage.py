"""Persistent JSONL Checkpoint Storage and Multi-Problem Isolation (Phase 4)."""

from typing import List, Dict, Any, Optional
import os
import re
import json
import logging

from retrace_mamr.memory.checkpoint import EpisodicCheckpoint
from retrace_mamr.memory.buffer import CheckpointBuffer

logger = logging.getLogger("ReTrace-CheckpointStore")


class CheckpointStore:
    """Manages versioned JSONL persistence and per-problem checkpoint isolation."""

    SCHEMA_VERSION = "1.0"

    def __init__(self, storage_dir: str = "results/phase4/checkpoints"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)

    @staticmethod
    def _safe_id(problem_id: Any) -> str:
        """Sanitizes problem_id for safe filesystem naming."""
        raw = str(problem_id).strip() or "default"
        return re.sub(r"[^a-zA-Z0-9_.-]", "_", raw)

    def get_checkpoint_path(self, problem_id: Any) -> str:
        return os.path.join(self.storage_dir, f"problem_{self._safe_id(problem_id)}_checkpoints.jsonl")

    def get_raw_log_path(self, problem_id: Any) -> str:
        return os.path.join(self.storage_dir, f"problem_{self._safe_id(problem_id)}_raw_turns.jsonl")

    def get_verification_audit_path(self, problem_id: Any) -> str:
        return os.path.join(self.storage_dir, f"problem_{self._safe_id(problem_id)}_verification_audit.jsonl")

    def save_verification_audit(self, verification_result: Any) -> str:
        """Persists a structured Phase 5 verification audit entry for a problem."""
        payload = verification_result.to_dict() if hasattr(verification_result, "to_dict") else dict(verification_result)
        pid = payload.get("problem_id", "default")
        path = self.get_verification_audit_path(pid)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
        return path

    def save_checkpoint(self, checkpoint: EpisodicCheckpoint) -> str:
        """Appends a single compact checkpoint record to its problem-isolated JSONL file."""
        path = self.get_checkpoint_path(checkpoint.problem_id)
        payload = checkpoint.to_dict()
        payload["schema_version"] = self.SCHEMA_VERSION
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
        return path

    def save_raw_turn_log(
        self,
        problem_id: Any,
        turn_id: int,
        checkpoint_id: str,
        meta_output: str,
        reasoner_output: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Stores full raw agent outputs separately from compact checkpoints for auditability."""
        path = self.get_raw_log_path(problem_id)
        record = {
            "schema_version": self.SCHEMA_VERSION,
            "problem_id": str(problem_id),
            "turn_id": int(turn_id),
            "checkpoint_id": checkpoint_id,
            "meta_output": meta_output,
            "reasoner_output": reasoner_output,
        }
        if extra:
            record.update(extra)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return path

    def save_buffer(self, buffer: CheckpointBuffer, overwrite: bool = True) -> str:
        """Persists all active checkpoints from a CheckpointBuffer."""
        path = self.get_checkpoint_path(buffer.problem_id)
        mode = "w" if overwrite else "a"
        with open(path, mode, encoding="utf-8") as f:
            for cp in buffer.checkpoints:
                payload = cp.to_dict()
                payload["schema_version"] = self.SCHEMA_VERSION
                f.write(json.dumps(payload) + "\n")
        return path

    def load_checkpoints(self, problem_id: Any) -> List[EpisodicCheckpoint]:
        """Loads checkpoints for a specific problem_id, safely skipping corrupted records."""
        path = self.get_checkpoint_path(problem_id)
        if not os.path.exists(path):
            return []

        loaded: List[EpisodicCheckpoint] = []
        target_pid = str(problem_id)
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    data = json.loads(line_str)
                    cp = EpisodicCheckpoint.from_dict(data)
                    # Enforce problem isolation even if a record was misplaced
                    if str(cp.problem_id) != target_pid:
                        logger.warning(
                            "Skipping mismatched problem_id '%s' (expected '%s') at line %d in %s",
                            cp.problem_id,
                            target_pid,
                            line_num,
                            path,
                        )
                        continue
                    loaded.append(cp)
                except Exception as e:
                    logger.warning("Skipping corrupted checkpoint record at line %d in %s: %s", line_num, path, e)

        return loaded

    def load_into_buffer(self, problem_id: Any, max_size: int = 3) -> CheckpointBuffer:
        """Loads persisted checkpoints for problem_id into a fresh bounded CheckpointBuffer."""
        buf = CheckpointBuffer(max_size=max_size, problem_id=str(problem_id))
        for cp in self.load_checkpoints(problem_id):
            buf.append(cp)
        return buf
