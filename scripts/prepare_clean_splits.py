"""Stage A/B/C Clean Split Builder & Decontamination Script (Roadmap pp. 8, 17).

Creates strictly disjoint, deduplicated development (`dev_200.jsonl`) and
training (`train_1000.jsonl`) splits from training sources (`GSM8K train`,
`MATH train` / `DeepScaleR`, or local JSONLs), decontaminated against all
evaluation test sets (`MATH-500`, `GSM8K test`) by normalized question text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def normalize_question_text(text: str) -> str:
    """Normalizes question text for exact and near-duplicate decontamination."""
    s = (text or "").lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\+\-\*/=\.\(\) ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def question_hash(text: str) -> str:
    """Returns a 16-char canonical SHA-256 hash of normalized question text."""
    norm = normalize_question_text(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    """Computes full SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _extract_q_text(rec: Dict[str, Any]) -> str:
    return str(rec.get("question") or rec.get("problem") or "").strip()


def _load_hf_train_sources(max_per_source: int = 10000) -> List[Dict[str, Any]]:
    """Loads public GSM8K train and MATH/DeepScaleR train splits via HuggingFace datasets."""
    from datasets import load_dataset

    collected: List[Dict[str, Any]] = []

    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    for idx, row in enumerate(gsm_train):
        if idx >= max_per_source:
            break
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        final = ans.split("####")[-1].strip() if "####" in ans else ans
        collected.append({
            "id": f"gsm8k_train_{idx}",
            "source": "openai/gsm8k:train",
            "question": q,
            "reference_answer": ans,
            "final_answer": final,
        })

    try:
        ds_train = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
        for idx, row in enumerate(ds_train):
            if idx >= max_per_source:
                break
            q = str(row.get("problem") or row.get("question") or "").strip()
            ans = str(row.get("solution") or row.get("answer") or "").strip()
            final = str(row.get("answer") or ans).strip()
            if q:
                collected.append({
                    "id": f"deepscaler_train_{idx}",
                    "source": "agentica-org/DeepScaleR-Preview-Dataset:train",
                    "question": q,
                    "reference_answer": ans,
                    "final_answer": final,
                })
    except Exception:
        pass

    return collected


def build_clean_splits(
    *,
    output_dir: str = "data",
    test_files: Optional[List[str]] = None,
    train_files: Optional[List[str]] = None,
    from_hf: bool = False,
    dev_size: int = 200,
    train_size: int = 1000,
    seed: int = 42,
    max_per_hf_source: int = 10000,
) -> Dict[str, Any]:
    """Deduplicates training candidates against test sets and writes dev/train JSONLs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if test_files is None:
        test_files = [
            p for p in ("data/gsm8k_test.jsonl", "data/math500_test.jsonl")
            if Path(p).exists()
        ]

    forbidden_hashes: Set[str] = set()
    test_counts: Dict[str, int] = {}
    for tf in test_files:
        p = Path(tf)
        if not p.exists():
            continue
        rows = _read_jsonl(p)
        test_counts[str(p)] = len(rows)
        for r in rows:
            q = _extract_q_text(r)
            if q:
                forbidden_hashes.add(question_hash(q))

    candidates: List[Dict[str, Any]] = []
    if train_files:
        for trf in train_files:
            p = Path(trf)
            if p.exists():
                for r in _read_jsonl(p):
                    candidates.append(dict(r))
    if from_hf:
        candidates.extend(_load_hf_train_sources(max_per_source=max_per_hf_source))

    seen_train_hashes: Set[str] = set()
    clean_pool: List[Dict[str, Any]] = []
    excluded_test_overlap = 0
    excluded_internal_dup = 0

    for rec in candidates:
        q = _extract_q_text(rec)
        if not q:
            continue
        qh = question_hash(q)
        if qh in forbidden_hashes:
            excluded_test_overlap += 1
            continue
        if qh in seen_train_hashes:
            excluded_internal_dup += 1
            continue
        seen_train_hashes.add(qh)
        rec_out = dict(rec)
        rec_out["canonical_question_hash"] = qh
        clean_pool.append(rec_out)

    rng = random.Random(seed)
    rng.shuffle(clean_pool)

    actual_dev = min(dev_size, len(clean_pool))
    dev_rows = clean_pool[:actual_dev]
    train_rows = clean_pool[actual_dev : actual_dev + train_size]

    dev_path = out_path / f"dev_{dev_size}.jsonl"
    train_path = out_path / f"train_{train_size}.jsonl"
    _write_jsonl(dev_path, dev_rows)
    _write_jsonl(train_path, train_rows)

    manifest = {
        "seed": seed,
        "test_files": test_counts,
        "forbidden_test_hashes": len(forbidden_hashes),
        "raw_candidates": len(candidates),
        "excluded_test_overlap": excluded_test_overlap,
        "excluded_internal_duplicates": excluded_internal_dup,
        "clean_pool_size": len(clean_pool),
        "dev_file": str(dev_path),
        "dev_count": len(dev_rows),
        "dev_sha256": file_sha256(dev_path),
        "train_file": str(train_path),
        "train_count": len(train_rows),
        "train_sha256": file_sha256(train_path),
    }
    manifest_path = out_path / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deduplicated dev & train splits")
    parser.add_argument("--output_dir", default="data")
    parser.add_argument("--test_files", nargs="*", default=None)
    parser.add_argument("--train_files", nargs="*", default=None)
    parser.add_argument("--from_hf", action="store_true")
    parser.add_argument("--dev_size", type=int, default=200)
    parser.add_argument("--train_size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_per_hf_source", type=int, default=10000)
    args = parser.parse_args()

    manifest = build_clean_splits(**vars(args))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
