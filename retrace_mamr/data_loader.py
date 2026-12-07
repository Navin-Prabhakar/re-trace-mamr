"""Dataset loading, validation, and preprocessing pipeline for ReTrace-MAMR (Phase 2).

Supports loading local JSONL files and Hugging Face datasets (GSM8K, MATH500),
with field validation, sample limit, reproducible seeding, and standard formatting.
"""

from typing import List, Dict, Any, Optional, Union
import os
import json
import random
import re
import socket
import logging

logger = logging.getLogger("ReTrace-DataLoader")


def is_internet_available(host: str = "huggingface.co", port: int = 443, timeout: float = 1.0) -> bool:
    """Fast check whether external connection to Hugging Face is reachable."""
    try:
        socket.setdefaulttimeout(timeout)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((host, port))
            return True
    except (socket.timeout, OSError):
        return False


class GSM8KAnswerExtractor:
    """Helper for extracting and cleaning final numerical answers from GSM8K text."""

    @staticmethod
    def extract_final_answer(answer_text: str) -> str:
        """Extracts the final answer appearing after '####' in GSM8K answers.
        
        Args:
            answer_text: Full reference answer string from GSM8K.
            
        Returns:
            Normalized final answer string, or the full text if '####' is absent.
        """
        if not answer_text:
            return ""
        
        if "####" in answer_text:
            parts = answer_text.split("####")
            candidate = parts[-1].strip()
            # Clean possible trailing periods, quotes, or currency symbols
            candidate = re.sub(r"^[\$€£¥\s]+", "", candidate)
            candidate = candidate.rstrip(".")
            return candidate.strip()
        
        # Fallback regex search for #### with potential formatting
        match = re.search(r"####\s*([^\n\r]+)", answer_text)
        if match:
            return match.group(1).strip().rstrip(".")
        
        return answer_text.strip()


class DatasetRecord:
    """Standardized representation of a reasoning problem record."""

    def __init__(
        self,
        record_id: Union[int, str],
        question: str,
        reference_answer: str,
        final_answer: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.id = record_id
        self.question = question
        self.reference_answer = reference_answer
        self.final_answer = final_answer
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        """Converts record to standard dictionary format."""
        return {
            "id": self.id,
            "question": self.question,
            "reference_answer": self.reference_answer,
            "final_answer": self.final_answer,
            "metadata": self.metadata,
        }

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key) if hasattr(self, key) else self.to_dict()[key]

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key) or key in self.to_dict()

    def __repr__(self) -> str:
        return f"DatasetRecord(id={self.id}, question='{self.question[:30]}...', final_answer='{self.final_answer}')"


class DatasetLoader:
    """Unified dataset loader for benchmarks and local problem sets."""

    REQUIRED_FIELDS = ["question", "final_answer"]

    @classmethod
    def validate_record(cls, record: Dict[str, Any], record_idx: int) -> Optional[DatasetRecord]:
        """Validates and normalizes raw record fields into a standard DatasetRecord.
        
        Args:
            record: Raw dictionary loaded from JSON/HF.
            record_idx: 1-based index used as fallback ID.
            
        Returns:
            Standardized DatasetRecord or None if record is invalid/empty.
        """
        if not isinstance(record, dict):
            logger.warning(f"Record at index {record_idx} is not a valid dict, skipping.")
            return None

        # Resolve ID
        record_id = record.get("id", record.get("idx", record_idx))

        # Resolve question / problem
        question = record.get("question") or record.get("problem")
        if not question or not str(question).strip():
            logger.warning(f"Record {record_id} is missing 'question' or 'problem', skipping.")
            return None
        question = str(question).strip()

        # Resolve reference_answer and final_answer
        if record.get("solution") and record.get("answer") and not record.get("reference_answer"):
            # MATH-500 format: 'solution' is full derivation, 'answer' is short target
            ref_raw = str(record["solution"]).strip()
            final_ans = str(record["answer"]).strip()
        else:
            ref_raw = record.get("reference_answer") or record.get("answer") or record.get("solution") or ""
            ref_raw = str(ref_raw).strip()

            # Extract or resolve final_answer
            if "final_answer" in record and record["final_answer"]:
                final_ans = str(record["final_answer"]).strip()
            elif "####" in ref_raw:
                final_ans = GSM8KAnswerExtractor.extract_final_answer(ref_raw)
            else:
                final_ans = ref_raw

        if not final_ans:
            logger.warning(f"Record {record_id} has empty final answer, skipping.")
            return None

        metadata = record.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        if "benchmark" in record and "benchmark" not in metadata:
            metadata["benchmark"] = record["benchmark"]

        return DatasetRecord(
            record_id=record_id,
            question=question,
            reference_answer=ref_raw or final_ans,
            final_answer=final_ans,
            metadata=metadata,
        )

    @classmethod
    def load_jsonl(
        cls,
        filepath: str,
        limit: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Loads and validates problem records from a local JSONL file.
        
        Args:
            filepath: Path to the .jsonl file.
            limit: Maximum number of records to load.
            seed: Random seed for reproducible sampling if limit < total.
            
        Returns:
            List of standardized dictionary records.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset file not found at: {filepath}")

        records: List[DatasetRecord] = []
        with open(filepath, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    raw_item = json.loads(line_str)
                    validated = cls.validate_record(raw_item, idx)
                    if validated is not None:
                        records.append(validated)
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping malformed JSON line {idx} in {filepath}: {e}")

        logger.info(f"Loaded {len(records)} valid records from {filepath}")
        return cls._apply_limit_and_seed(records, limit, seed)

    @classmethod
    def load_hf_dataset(
        cls,
        dataset_name: str = "openai/gsm8k",
        config: Optional[str] = "main",
        split: str = "test",
        limit: Optional[int] = None,
        seed: Optional[int] = None,
        fallback_path: Optional[str] = "data/gsm8k_sample.jsonl",
    ) -> List[Dict[str, Any]]:
        """Loads problems from Hugging Face Datasets with fallback to local cache.
        
        Args:
            dataset_name: Hugging Face dataset identifier.
            config: Dataset configuration name (e.g. 'main'), or None when dataset has no config.
            split: Split to load ('train' or 'test').
            limit: Optional limit on the number of samples.
            seed: Reproducible sampling seed.
            fallback_path: Local JSONL path if network/HF loading is unavailable.
            
        Returns:
            List of standardized dictionary records.
        """
        # If offline or Hugging Face Hub unreachable, immediately use local fallback
        if not is_internet_available():
            logger.info("External internet/HuggingFace Hub unreachable; activating instant local fallback.")
            if fallback_path and os.path.exists(fallback_path):
                return cls.load_jsonl(fallback_path, limit=limit, seed=seed)
            raise RuntimeError(f"Cannot reach Hugging Face and fallback path '{fallback_path}' does not exist.")

        try:
            from datasets import load_dataset
            logger.info(f"Loading Hugging Face dataset '{dataset_name}' ({config}), split='{split}'...")
            if config:
                hf_data = load_dataset(dataset_name, config, split=split)
            else:
                hf_data = load_dataset(dataset_name, split=split)
            
            raw_records: List[DatasetRecord] = []
            for idx, item in enumerate(hf_data, start=1):
                validated = cls.validate_record(dict(item), idx)
                if validated is not None:
                    raw_records.append(validated)

            logger.info(f"Successfully loaded {len(raw_records)} records from Hugging Face.")
            return cls._apply_limit_and_seed(raw_records, limit, seed)

        except Exception as e:
            logger.warning(f"Hugging Face loading failed ({e}). Attempting fallback to local dataset...")
            if fallback_path and os.path.exists(fallback_path):
                logger.info(f"Using local fallback file: {fallback_path}")
                return cls.load_jsonl(fallback_path, limit=limit, seed=seed)
            raise RuntimeError(f"Could not load Hugging Face dataset '{dataset_name}' and no fallback was found: {e}")

    @classmethod
    def _apply_limit_and_seed(
        cls,
        records: List[DatasetRecord],
        limit: Optional[int],
        seed: Optional[int],
    ) -> List[Dict[str, Any]]:
        """Applies reproducible sampling or sequential truncation."""
        if not records:
            return []

        if limit is not None and limit > 0 and limit < len(records):
            if seed is not None:
                rng = random.Random(seed)
                # Deterministic reproducible sample
                indices = sorted(rng.sample(range(len(records)), limit))
                selected = [records[i] for i in indices]
            else:
                selected = records[:limit]
        else:
            selected = records

        return [rec.to_dict() for rec in selected]

    @classmethod
    def load_benchmark(
        cls,
        dataset_name: str,
        split: str = "test",
        limit: Optional[int] = None,
        seed: Optional[int] = None,
        base_dir: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Uniformly loads sample, gsm8k, math500, local JSONL paths, or arbitrary HF datasets."""
        root = base_dir or "."
        key = str(dataset_name).strip()
        low = key.lower()

        if low == "sample":
            return cls.load_jsonl(os.path.join(root, "data", "sample.jsonl"), limit=limit, seed=seed)
        if low in ("gsm8k", "openai/gsm8k"):
            cached_full = os.path.join(root, "data", f"gsm8k_{split}.jsonl")
            fallback = cached_full if os.path.exists(cached_full) else os.path.join(root, "data", "gsm8k_sample.jsonl")
            if os.path.exists(cached_full):
                return cls.load_jsonl(cached_full, limit=limit, seed=seed)
            return cls.load_hf_dataset(
                dataset_name="openai/gsm8k",
                config="main",
                split=split,
                limit=limit,
                seed=seed,
                fallback_path=fallback,
            )
        if low in ("math500", "math-500", "huggingfaceh4/math-500"):
            cached_full = os.path.join(root, "data", f"math500_{split}.jsonl")
            fallback = cached_full if os.path.exists(cached_full) else os.path.join(root, "data", "math500_sample.jsonl")
            if os.path.exists(cached_full):
                return cls.load_jsonl(cached_full, limit=limit, seed=seed)
            return cls.load_hf_dataset(
                dataset_name="HuggingFaceH4/MATH-500",
                config=None,
                split=split,
                limit=limit,
                seed=seed,
                fallback_path=fallback,
            )
        if low.endswith(".jsonl") or os.path.exists(key):
            return cls.load_jsonl(key, limit=limit, seed=seed)

        return cls.load_hf_dataset(
            dataset_name=key,
            config=None,
            split=split,
            limit=limit,
            seed=seed,
            fallback_path=None,
        )
