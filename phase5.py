"""ReTrace-MAMR Phase 5 CLI: Checkpoint Verification and Recovery Eligibility.

Runs strictly on CPU (no GPU or LLM calls required) to verify Phase 4 checkpoints,
demonstrate PASSED / FAILED / PENDING outcomes, and produce structured audit logs.

Usage:
    python phase5.py --mode demo
    python phase5.py --mode verify_saved --checkpoint_dir results/phase4/checkpoints
"""

import sys
import os
import glob
import json
import argparse
import logging
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.memory import (
    CheckpointBuilder,
    CheckpointBuffer,
    CheckpointStore,
    CheckpointVerifier,
    EpisodicCheckpoint,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase5-Verifier")


def load_verification_config(config_path: str) -> dict:
    defaults = {
        "enabled": True,
        "tolerance": 1e-4,
        "eligibility": {
            "require_passed_status": True,
            "allow_pending": False,
            "allow_not_checked": False,
            "allow_failed": False,
        },
        "logging": {"storage_dir": os.path.join(BASE_DIR, "results", "phase5", "checkpoints")},
    }
    if os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            cfg = raw.get("checkpoint_verification", {})
            defaults.update(cfg)
        except Exception as e:
            logger.warning("Could not parse %s (%s); using defaults.", config_path, e)
    return defaults


def run_demo(verifier: CheckpointVerifier, out_dir: str):
    """Demonstrates PASSED, FAILED, and PENDING checkpoint verification examples."""
    builder = CheckpointBuilder()
    store = CheckpointStore(storage_dir=out_dir)

    cp_passed = builder.build_checkpoint(
        problem_id="p5_demo_pass",
        turn_id=1,
        agent_role="reasoner",
        reasoner_output="12 * 5 = 60\n12 * 10 = 120\n60 + 120 = 180\nFinal Answer: 180",
        meta_output="Break 15 * 12 into 12*5 + 12*10.",
        token_count=45,
        token_position=45,
    )

    cp_failed = builder.build_checkpoint(
        problem_id="p5_demo_fail",
        turn_id=1,
        agent_role="reasoner",
        reasoner_output="5040 / 4 = 2520\nFinal Answer: 2520",
        meta_output="Divide 5040 by 4.",
        token_count=20,
        token_position=20,
    )

    cp_pending = builder.build_checkpoint(
        problem_id="p5_demo_pending",
        turn_id=1,
        agent_role="reasoner",
        reasoner_output="Let 2*x + 5 = 15, then we solve symbolically for x.",
        meta_output="Set up linear equation.",
        token_count=18,
        token_position=18,
        equations=["2*x + 5 = 15"],
    )

    print("\n" + "=" * 72)
    print("       ReTrace-MAMR Phase 5: Checkpoint Verification Demonstration")
    print("=" * 72)
    results = []
    for label, cp in [("PASSED Example", cp_passed), ("FAILED Example", cp_failed), ("PENDING Example", cp_pending)]:
        res = verifier.verify_and_attach(cp)
        store.save_checkpoint(cp)
        store.save_verification_audit(res)
        results.append(res.to_dict())
        print(f"\n[{label}] id={cp.checkpoint_id}")
        print(f"  Status          : {res.verification_status}")
        print(f"  Eligible        : {res.eligible_for_recovery}")
        print(f"  Heuristic Conf. : {res.verification_confidence} (non-calibrated check ratio)")
        print(f"  Missing Signals : {res.missing_signals}")
        print(f"  Reasons         : {res.verification_reasons}")

    print("\n" + "=" * 72 + "\n")
    return results


def run_verify_saved(verifier: CheckpointVerifier, checkpoint_dir: str, out_dir: str):
    """Loads saved Phase 4 checkpoint JSONL files and verifies every checkpoint."""
    files = sorted(glob.glob(os.path.join(checkpoint_dir, "problem_*_checkpoints.jsonl")))
    store = CheckpointStore(storage_dir=out_dir)

    print("\n" + "=" * 72)
    print("    ReTrace-MAMR Phase 5: Verifying Saved Phase 4 Checkpoints")
    print("=" * 72)
    print(f" Source Directory : {checkpoint_dir}")
    print(f" Files Found      : {len(files)}")

    summary_counts = {"PASSED": 0, "FAILED": 0, "PENDING": 0, "NOT_CHECKED": 0}
    all_results = []

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                cp = EpisodicCheckpoint.from_dict(json.loads(line))
                res = verifier.verify_and_attach(cp)
                store.save_checkpoint(cp)
                store.save_verification_audit(res)
                summary_counts[res.verification_status] = summary_counts.get(res.verification_status, 0) + 1
                all_results.append(res.to_dict())
                print(
                    f"  - {cp.checkpoint_id:<20} | status={res.verification_status:<10} "
                    f"| eligible={str(res.eligible_for_recovery):<5} | conf={res.verification_confidence}"
                )

    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, f"phase5_verification_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"counts": summary_counts, "results": all_results}, f, indent=2)

    print("-" * 72)
    print(f" Summary Counts   : {summary_counts}")
    print(f" Saved Summary    : {summary_path}")
    print("=" * 72 + "\n")


def main():
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Phase 5: Checkpoint Verifier CLI")
    parser.add_argument("--config", type=str, default=os.path.join(BASE_DIR, "configs", "verification_config.yaml"))
    parser.add_argument("--mode", type=str, default="demo", choices=["demo", "verify_saved"])
    parser.add_argument("--checkpoint_dir", type=str, default=os.path.join(BASE_DIR, "results", "phase4", "checkpoints"))
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_verification_config(args.config)
    out_dir = args.output_dir or cfg.get("logging", {}).get("storage_dir", os.path.join(BASE_DIR, "results", "phase5", "checkpoints"))
    verifier = CheckpointVerifier(max_discrepancy_tolerance=cfg.get("tolerance", 1e-4), config=cfg)

    if args.mode == "demo":
        run_demo(verifier, out_dir)
    else:
        run_verify_saved(verifier, args.checkpoint_dir, out_dir)


if __name__ == "__main__":
    main()
