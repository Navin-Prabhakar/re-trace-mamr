"""Stage A Auditable Run Schema & Invariant Validators (Page 26).

Produces and validates per-run artifacts so every decision and table row can be
reconstructed and audited without re-querying the LLM:
  - manifest.json
  - turns.jsonl
  - decisions.jsonl
  - branches.jsonl
  - grades.jsonl
  - summary.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


SCHEMA_VERSION = "stage_a_v1"

REQUIRED_MANIFEST_KEYS = (
    "run_uuid",
    "commit",
    "config_digest",
    "dataset_source",
    "revision",
    "split",
    "item_hash",
    "seed_derivation",
    "model_id",
    "tokenizer_id",
    "actual_backend",
    "prompt_hashes",
    "generation_settings",
    "device",
    "library_versions",
)

SUMMARY_COLUMNS = (
    "run_id",
    "unique_item_count",
    "trials",
    "accuracy",
    "cost",
    "uncertainty",
    "transitions",
    "action_support",
    "eligibility",
    "errors",
    "exclusions",
)


def stable_digest(payload: Any) -> str:
    """Returns a deterministic SHA-256 hex prefix (16 chars) for JSON-serializable data."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def get_git_commit() -> str:
    """Returns current HEAD commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_library_versions() -> Dict[str, str]:
    """Captures core runtime library versions for manifest reproducibility."""
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "datasets", "sympy", "numpy", "scikit-learn"):
        try:
            mod = __import__(pkg.replace("-", "_"))
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[pkg] = "not_installed"
    return versions


def build_manifest(
    *,
    dataset_source: str,
    revision: str,
    split: str,
    items: List[Dict[str, Any]],
    seed_derivation: Dict[str, Any],
    model_id: str,
    tokenizer_id: str,
    actual_backend: str,
    prompt_hashes: Dict[str, str],
    generation_settings: Dict[str, Any],
    device: str,
    config: Dict[str, Any],
    run_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    """Constructs a complete manifest.json dictionary."""
    return {
        "schema_version": SCHEMA_VERSION,
        "run_uuid": run_uuid or str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "commit": get_git_commit(),
        "config_digest": stable_digest(config),
        "dataset_source": dataset_source,
        "revision": revision,
        "split": split,
        "item_hash": stable_digest([str(it.get("id", "")) for it in items]),
        "seed_derivation": seed_derivation,
        "model_id": model_id,
        "tokenizer_id": tokenizer_id,
        "actual_backend": actual_backend,
        "prompt_hashes": prompt_hashes,
        "generation_settings": generation_settings,
        "device": device,
        "library_versions": get_library_versions(),
    }


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_auditable_run_dir(
    run_dir: Path,
    *,
    manifest: Dict[str, Any],
    turns: List[Dict[str, Any]],
    decisions: List[Dict[str, Any]],
    grades: List[Dict[str, Any]],
    branches: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Writes all Stage A artifacts to run_dir and generates summary.csv."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    _write_jsonl(run_dir / "turns.jsonl", turns)
    _write_jsonl(run_dir / "decisions.jsonl", decisions)
    _write_jsonl(run_dir / "branches.jsonl", branches or [])
    _write_jsonl(run_dir / "grades.jsonl", grades)

    summary_row = rebuild_summary_from_saved_rows(run_dir)
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        writer.writerow(summary_row)

    return run_dir


def rebuild_summary_from_saved_rows(run_dir: Path) -> Dict[str, Any]:
    """Rebuilds summary metrics from saved JSON/JSONL artifacts and enforces invariants."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError("Missing manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest or manifest[key] in (None, ""):
            raise ValueError(f"Missing or empty manifest key: {key}")
    if manifest["actual_backend"] in ("unknown", "mock_fallback"):
        raise ValueError(f"Invalid actual_backend in manifest: {manifest['actual_backend']}")

    turns = _read_jsonl(run_dir / "turns.jsonl")
    decisions = _read_jsonl(run_dir / "decisions.jsonl")
    grades = _read_jsonl(run_dir / "grades.jsonl")

    # Check duplicate episode+turn keys and mixed revisions
    seen_turn_keys = set()
    tokens_by_episode: Dict[str, int] = {}
    revisions = set()
    for t in turns:
        key = (str(t.get("episode_id")), int(t.get("turn_id", -1)))
        if key in seen_turn_keys:
            raise ValueError(f"Duplicate turn key detected: {key}")
        seen_turn_keys.add(key)
        if "revision" in t:
            revisions.add(t["revision"])
        ep = str(t.get("episode_id"))
        tokens_by_episode[ep] = tokens_by_episode.get(ep, 0) + int(t.get("tokens_generated", 0))

    if len(revisions) > 1:
        raise ValueError(f"Mixed revisions detected in turns.jsonl: {sorted(revisions)}")

    token_cap = int(manifest.get("generation_settings", {}).get("token_budget", 4096))
    for ep, ep_tokens in tokens_by_episode.items():
        if ep_tokens > token_cap:
            raise ValueError(f"Episode {ep} exceeded generated-token cap: {ep_tokens} > {token_cap}")

    seen_grade_eps = set()
    correct_count = 0
    initial_right = 0
    final_right = 0
    repaired = 0
    harmed = 0
    timeout_count = 0
    for g in grades:
        ep = str(g.get("episode_id"))
        if ep in seen_grade_eps:
            raise ValueError(f"Duplicate grade episode_id detected: {ep}")
        seen_grade_eps.add(ep)
        init_ok = bool(g.get("initial_correctness", False))
        fin_ok = bool(g.get("final_correctness", False))
        if init_ok:
            initial_right += 1
        if fin_ok:
            final_right += 1
            correct_count += 1
        if not init_ok and fin_ok:
            repaired += 1
        if init_ok and not fin_ok:
            harmed += 1
        if g.get("timeout"):
            timeout_count += 1

    action_counts: Dict[str, int] = {}
    eligible_count = 0
    for d in decisions:
        act = str(d.get("executed_action") or d.get("chosen_action") or "UNKNOWN")
        action_counts[act] = action_counts.get(act, 0) + 1
        if d.get("eligible_checkpoint_ids"):
            eligible_count += 1

    trials = len(grades)
    unique_items = len({str(g.get("question_id", g.get("episode_id"))) for g in grades})
    accuracy = round(correct_count / trials, 4) if trials > 0 else 0.0
    mean_cost = round(sum(tokens_by_episode.values()) / trials, 2) if trials > 0 else 0.0

    return {
        "run_id": manifest["run_uuid"],
        "unique_item_count": unique_items,
        "trials": trials,
        "accuracy": accuracy,
        "cost": mean_cost,
        "uncertainty": json.dumps({"initial_right": initial_right, "final_right": final_right}),
        "transitions": json.dumps({"repaired": repaired, "harmed": harmed}),
        "action_support": json.dumps(action_counts, sort_keys=True),
        "eligibility": eligible_count,
        "errors": timeout_count,
        "exclusions": 0,
    }


def validate_run_directory(run_dir: Path) -> Tuple[bool, List[str]]:
    """Validates all artifacts and invariants in a Stage A run directory."""
    errors: List[str] = []
    run_dir = Path(run_dir)
    for fname in ("manifest.json", "turns.jsonl", "decisions.jsonl", "grades.jsonl", "summary.csv"):
        if not (run_dir / fname).exists():
            errors.append(f"Missing required artifact: {fname}")
    if errors:
        return False, errors

    try:
        rebuild_summary_from_saved_rows(run_dir)
    except Exception as exc:
        errors.append(str(exc))

    return len(errors) == 0, errors
