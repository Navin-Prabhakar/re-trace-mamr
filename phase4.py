"""ReTrace-MAMR Phase 4 CLI: Checkpoint Creation and Bounded Episodic Memory.

Loads settings from configs/memory_config.yaml and runs observational checkpoint
creation, bounded K-window buffering, and JSONL persistence alongside the Phase 3
Meta-Thinker + Reasoner pipeline.

Usage:
    # Local Windows CPU test (mock mode):
    python phase4.py --mode demo
    python phase4.py --mode eval --num_questions 3 --backend mock

    # PARAM Rudra A100 GPU integration test (via SLURM):
    python phase4.py --mode eval --num_questions 3 --backend huggingface --device cuda
"""

import sys
import os
import argparse
import logging
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.agents.pipeline import TwoAgentPipeline
from retrace_mamr.data_loader import DatasetLoader
from retrace_mamr.eval.metrics import format_metrics_table
from retrace_mamr.memory import CheckpointBuilder, CheckpointBuffer, CheckpointStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase4-Runner")


def load_memory_config(config_path: str) -> dict:
    """Loads Phase 4 memory configuration from YAML with safe defaults."""
    defaults = {
        "enabled": True,
        "max_window_k": 3,
        "summary_max_chars": 280,
        "max_facts": 5,
        "max_equations": 5,
        "storage_dir": os.path.join(BASE_DIR, "results", "phase4", "checkpoints"),
        "persistence_format": "jsonl",
        "logging_level": "INFO",
    }
    if os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            cfg = raw.get("checkpoint_memory", {})
            defaults.update(cfg)
        except Exception as e:
            logger.warning("Could not parse %s (%s); using defaults.", config_path, e)
    return defaults


def run_demo(args, mem_cfg: dict):
    """Demonstrates multi-turn checkpoint creation, K-window eviction, and JSONL reload."""
    k_val = args.k or mem_cfg["max_window_k"]
    print("\n" + "=" * 70)
    print(f"   ReTrace-MAMR Phase 4: Bounded Episodic Memory Demo (K={k_val})")
    print("=" * 70)

    builder = CheckpointBuilder(
        summary_max_chars=mem_cfg["summary_max_chars"],
        max_facts=mem_cfg["max_facts"],
        max_equations=mem_cfg["max_equations"],
    )
    buf = CheckpointBuffer(max_size=k_val, problem_id="demo_q1")
    store = CheckpointStore(storage_dir=args.storage_dir or mem_cfg["storage_dir"])

    turns = [
        ("We first compute 15 * 10 = 150.", "Break 15 * 12 into 15 * 10 and 15 * 2."),
        ("Next we compute 15 * 2 = 30.", "Compute the second partial product 15 * 2."),
        ("Adding partial products: 150 + 30 = 180.", "Combine the partial products."),
        ("Double checking: 180 / 12 = 15. Final Answer: 180", "Verify by division and finalize."),
        ("Confirmed final answer is \\boxed{180}.", "Confirm final answer."),
    ]

    cum_tokens = 0
    for turn_idx, (r_out, m_out) in enumerate(turns, start=1):
        tok = max(1, int(len(r_out.split()) * 1.3))
        cum_tokens += tok
        cp = builder.build_checkpoint(
            problem_id="demo_q1",
            turn_id=turn_idx,
            agent_role="reasoner",
            reasoner_output=r_out,
            meta_output=m_out,
            token_count=tok,
            token_position=cum_tokens,
        )
        buf.append(cp)
        store.save_raw_turn_log("demo_q1", turn_idx, cp.checkpoint_id, m_out, r_out)

    cp_path = store.save_buffer(buf, overwrite=True)
    reloaded = store.load_into_buffer("demo_q1", max_size=k_val)

    print(f" Total turns executed     : {len(turns)}")
    print(f" Active checkpoints in buf: {len(buf)} (max K={k_val})")
    print(f" Evictions logged         : {len(buf.eviction_log)}")
    print(f" Persisted JSONL file     : {cp_path}")
    print(f" Reloaded checkpoints     : {len(reloaded)}")
    print("-" * 70)
    print(reloaded.format_compact_progress())
    print("=" * 70 + "\n")


def run_pipeline_with_memory(args, mem_cfg: dict):
    """Runs Phase 3 TwoAgentPipeline with Phase 4 observational checkpoint memory enabled."""
    k_val = args.k or mem_cfg["max_window_k"]
    storage_dir = args.storage_dir or mem_cfg["storage_dir"]
    enabled = not args.disable_memory and mem_cfg.get("enabled", True)

    print("\n" + "=" * 70)
    print(f"   ReTrace-MAMR Phase 4: Pipeline + Episodic Memory (K={k_val}, enabled={enabled})")
    print("=" * 70)

    if args.dataset == "sample":
        records = DatasetLoader.load_jsonl(
            os.path.join(BASE_DIR, "data", "sample.jsonl"),
            limit=args.num_questions,
            seed=args.seed,
        )
    else:
        records = DatasetLoader.load_hf_dataset(
            dataset_name="openai/gsm8k",
            split="test",
            limit=args.num_questions,
            seed=args.seed,
            fallback_path=os.path.join(BASE_DIR, "data", "gsm8k_sample.jsonl"),
        )

    pipeline = TwoAgentPipeline(
        backend=args.backend,
        model_name=args.model_name,
        device=args.device,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        enable_memory=enabled,
        memory_k=k_val,
        memory_storage_dir=storage_dir,
        summary_max_chars=mem_cfg["summary_max_chars"],
        max_facts=mem_cfg["max_facts"],
        max_equations=mem_cfg["max_equations"],
    )

    eval_pack = pipeline.evaluate_records(records)
    metrics = eval_pack["metrics"]
    results = eval_pack["results"]

    out_dir = os.path.join(BASE_DIR, "results", "phase4")
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = os.path.join(out_dir, f"phase4_memory_k{k_val}_{args.num_questions}q_{ts}.json")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"timestamp": ts, "memory_config": mem_cfg, "metrics": metrics, "results": results}, f, indent=2)

    print("\n" + format_metrics_table(metrics, max_rows=args.num_questions))
    print(f" Memory Enabled         : {enabled} (K={k_val})")
    print(f" Checkpoints Directory  : {storage_dir}")
    print(f" Results Saved to       : {out_file}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Phase 4: Checkpoint Creation & Bounded Memory")
    parser.add_argument("--config", type=str, default=os.path.join(BASE_DIR, "configs", "memory_config.yaml"))
    parser.add_argument("--mode", type=str, default="demo", choices=["demo", "eval"])
    parser.add_argument("--k", type=int, default=None, help="Override max checkpoint window K (1, 2, 3, or 5)")
    parser.add_argument("--disable_memory", action="store_true", help="Disable observational checkpoint memory")
    parser.add_argument("--storage_dir", type=str, default=None, help="Override checkpoint storage directory")
    parser.add_argument("--backend", type=str, default="mock", choices=["mock", "huggingface", "api"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--dataset", type=str, default="sample", choices=["sample", "gsm8k"])
    parser.add_argument("--num_questions", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mem_cfg = load_memory_config(args.config)
    if args.mode == "demo":
        run_demo(args, mem_cfg)
    else:
        run_pipeline_with_memory(args, mem_cfg)


if __name__ == "__main__":
    main()
