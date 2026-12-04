"""ReTrace-MAMR Phase 3 CLI: Qwen2.5-3B Multi-Agent Integration on PARAM Rudra (IIT Patna).

Supports:
1. Environment and GPU diagnostics (--mode test_env)
2. Model loading and VRAM benchmarking (--mode test_load)
3. Single-question two-agent deliberation (--mode single)
4. Multi-question benchmark evaluation (--mode eval --num_questions 5 or 20)

Usage:
    # On Windows (mock mode for local logic testing):
    python phase3.py --mode test_env
    python phase3.py --mode single --backend mock
    python phase3.py --mode eval --num_questions 5 --backend mock

    # On PARAM Rudra (via SLURM batch job with A100 GPU):
    python phase3.py --mode test_env
    python phase3.py --mode test_load --backend huggingface --device cuda
    python phase3.py --mode single --backend huggingface --device cuda
    python phase3.py --mode eval --num_questions 5 --backend huggingface --device cuda
    python phase3.py --mode eval --num_questions 20 --backend huggingface --device cuda
"""

import sys
import os
import time
import argparse
import logging
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.pipeline import TwoAgentPipeline
from retrace_mamr.data_loader import DatasetLoader
from retrace_mamr.eval.metrics import format_metrics_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase3-Runner")


def run_test_env():
    """Prints diagnostic hardware, CUDA, and environment details for PARAM Rudra."""
    print("\n" + "=" * 70)
    print("      ReTrace-MAMR Phase 3: Cluster & GPU Diagnostic Report")
    print("=" * 70)
    info = LLMClient.get_device_info()

    print(f" OS Platform         : {info.get('platform')}")
    print(f" Python Version      : {sys.version.split()[0]}")
    print(f" PyTorch Version     : {info.get('torch_version', 'Not installed')}")
    print(f" CUDA Available      : {info.get('cuda_available')}")

    if info.get("cuda_available"):
        print(f" CUDA Runtime Version: {info.get('cuda_version')}")
        print(f" GPU Device Count    : {info.get('device_count')}")
        print("-" * 70)
        for d in info.get("devices", []):
            print(f"   [GPU {d['id']}] {d['name']}")
            print(f"          Total VRAM    : {d['total_memory_gb']} GB")
            print(f"          Compute Cap   : {d['major']}.{d['minor']}")
            print(f"          BF16 Support  : {d['bf16_supported']}")
    else:
        print("\n[!] No CUDA GPU detected in current execution environment.")
        print("    If running locally on Windows: this is expected (use --backend mock).")
        print("    If on PARAM Rudra: verify you are inside an allocated SLURM GPU job.")
    print("=" * 70 + "\n")


def run_test_load(args):
    """Benchmarks model loading time and initial VRAM allocation."""
    print("\n" + "=" * 70)
    print("     ReTrace-MAMR Phase 3: Model Loading & Memory Benchmark")
    print("=" * 70)
    print(f" Target Model    : {args.model_name}")
    print(f" Target Device   : {args.device}")
    print(f" Cache Directory : {args.cache_dir or 'Default (~/.cache/huggingface)'}")
    print("-" * 70)

    t0 = time.time()
    client = LLMClient(
        backend=args.backend,
        model_name=args.model_name,
        device=args.device,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    load_time = time.time() - t0

    print(f"[OK] Model backend initialized: {client.backend}")
    print(f"[OK] Time taken to initialize : {load_time:.2f} seconds")

    try:
        import torch
        if torch.cuda.is_available() and client.device != "cpu":
            vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            vram_res = torch.cuda.memory_reserved() / (1024 ** 3)
            print(f"[OK] GPU VRAM Allocated       : {vram_alloc:.2f} GB")
            print(f"[OK] GPU VRAM Reserved        : {vram_res:.2f} GB")
    except Exception:
        pass
    print("=" * 70 + "\n")


def run_single_inference(args):
    """Executes a complete 2-agent deliberation step on a single mathematical problem."""
    print("\n" + "=" * 70)
    print("       ReTrace-MAMR Phase 3: Single-Problem 2-Agent Deliberation")
    print("=" * 70)

    problem = args.question or "What is 15 multiplied by 12?"
    ref_answer = args.reference or "180"

    print(f" Problem Statement : {problem}")
    print(f" Ground Truth Ref  : {ref_answer}")
    print(f" Model Backend     : {args.backend} ({args.model_name})")
    print("-" * 70)

    pipeline = TwoAgentPipeline(
        backend=args.backend,
        model_name=args.model_name,
        device=args.device,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )

    res = pipeline.solve_problem(
        question=problem,
        question_id=1,
        reference_answer=ref_answer,
    )

    print("\n[AGENT 1: META-THINKER STRATEGY & DECOMPOSITION]")
    print(res["meta_output"])
    print(f"(Latency: {res['meta_latency_s']}s | Tokens: {res['meta_tokens']})")

    print("\n[AGENT 2: REASONER DERIVATION & COMPUTATION]")
    print(res["reasoner_output"])
    print(f"(Latency: {res['reasoner_latency_s']}s | Tokens: {res['reasoner_tokens']})")

    print("-" * 70)
    print(f" Extracted Final Answer : {res['extracted_answer']}")
    print(f" Correctness Evaluation : {'PASS [OK]' if res['is_correct'] else 'FAIL [X]'}")
    print(f" Total Turn Time        : {res['inference_time_s']}s")
    print(f" Total Tokens Generated : {res['total_tokens']}")
    print("=" * 70 + "\n")


def run_benchmark_eval(args):
    """Evaluates N questions from GSM8K using the two-agent reasoning pipeline."""
    print("\n" + "=" * 70)
    print(f"   ReTrace-MAMR Phase 3: Benchmark Evaluation ({args.num_questions} Questions)")
    print("=" * 70)

    # 1. Load Dataset
    if args.dataset == "sample":
        dataset_path = os.path.join(BASE_DIR, "data", "sample.jsonl")
        records = DatasetLoader.load_jsonl(dataset_path, limit=args.num_questions, seed=args.seed)
    else:
        # Load GSM8K
        records = DatasetLoader.load_hf_dataset(
            dataset_name="openai/gsm8k",
            split="test",
            limit=args.num_questions,
            seed=args.seed,
            fallback_path=os.path.join(BASE_DIR, "data", "gsm8k_sample.jsonl"),
        )

    print(f"[OK] Loaded {len(records)} test questions.")

    # 2. Initialize Two-Agent Pipeline
    pipeline = TwoAgentPipeline(
        backend=args.backend,
        model_name=args.model_name,
        device=args.device,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )

    # 3. Execute Evaluation
    print(f"[*] Running inference across {len(records)} questions...")
    eval_pack = pipeline.evaluate_records(records)
    metrics = eval_pack["metrics"]
    results = eval_pack["results"]

    # 4. Save Results
    out_dir = args.output_dir or os.path.join(BASE_DIR, "results", "phase3")
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = os.path.join(out_dir, f"phase3_eval_{args.num_questions}q_{timestamp}.json")

    save_payload = {
        "timestamp": timestamp,
        "config": {
            "model_name": args.model_name,
            "backend": args.backend,
            "device": args.device,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "num_questions": args.num_questions,
            "seed": args.seed,
        },
        "metrics": metrics,
        "results": results,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(save_payload, f, indent=2)

    # 5. Display Formatted Metrics
    print("\n" + format_metrics_table(metrics, max_rows=args.num_questions))
    print(f" Total Inference Time   : {metrics.get('total_inference_time_s', 0)}s")
    print(f" Avg Time per Question  : {metrics.get('avg_inference_time_per_q_s', 0)}s")
    print(f" Total Tokens Generated : {metrics.get('total_tokens_generated', 0)}")
    print(f" Results Saved to       : {out_file}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Phase 3: Qwen2.5-3B Integration on PARAM Rudra")
    parser.add_argument("--mode", type=str, default="test_env",
                        choices=["test_env", "test_load", "single", "eval"],
                        help="Execution mode: test_env, test_load, single, eval")
    parser.add_argument("--backend", type=str, default="mock",
                        choices=["mock", "huggingface", "api"],
                        help="Inference backend: 'mock' (default for local CPU), 'huggingface' (PARAM Rudra GPU)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Target device: 'auto' (default), 'cuda', or 'cpu'")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct",
                        help="Hugging Face model identifier or local weights path")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="HuggingFace cache directory (e.g., $SCRATCH/hf_cache)")
    parser.add_argument("--local_files_only", action="store_true",
                        help="Force offline loading from cache without internet connection")
    parser.add_argument("--num_questions", type=int, default=5,
                        help="Number of questions for evaluation (e.g. 1, 5, 20)")
    parser.add_argument("--dataset", type=str, default="sample",
                        choices=["sample", "gsm8k"],
                        help="Dataset source: 'sample' or 'gsm8k'")
    parser.add_argument("--question", type=str, default=None,
                        help="Custom single question for --mode single")
    parser.add_argument("--reference", type=str, default=None,
                        help="Custom reference answer for --mode single")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=1024,
                        help="Maximum generation tokens per agent turn")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to store evaluation JSON artifacts")

    args = parser.parse_args()

    if args.mode == "test_env":
        run_test_env()
    elif args.mode == "test_load":
        run_test_load(args)
    elif args.mode == "single":
        run_single_inference(args)
    elif args.mode == "eval":
        run_benchmark_eval(args)


if __name__ == "__main__":
    main()

