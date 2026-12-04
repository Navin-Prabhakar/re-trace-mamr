"""ReTrace-MAMR: Unified Project Entrypoint & CLI.

Supports reproduction of baselines, ablation studies, controller training,
interactive deliberation, test execution, and starting the web dashboard.
"""

import sys
import os
import argparse
import json
import logging

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.eval.math_eval import MathEvaluator
from retrace_mamr.experiments.reproduce import run_benchmark_comparison
from retrace_mamr.experiments.ablation import run_ablation_suite
from retrace_mamr.train.collect_logs import TrajectoryCollector
from retrace_mamr.train.train_controller import ControllerTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ReTrace-Main")


def cmd_test():
    """Runs the unit and integration test suite."""
    import unittest
    logger.info("Executing comprehensive test suite across retrace_mamr modules...")
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(BASE_DIR, "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


def cmd_reproduce(args):
    """Executes baseline comparison across models."""
    eval_data = []
    if args.dataset and os.path.exists(args.dataset):
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    eval_data.append(json.loads(line))
    else:
        # Default test problems
        eval_data = [
            {"problem": "What is 15 * 12?", "answer": "180"},
            {"problem": "Determine the number of ways to arrange the letters of the word 'ELLIPSE'.", "answer": "1260"},
            {"problem": "Solve 2*x + 5 = 15.", "answer": "5"},
        ]

    output_dir = args.output_dir or os.path.join(BASE_DIR, "outputs")
    results = run_benchmark_comparison(
        dataset=eval_data,
        backend=args.backend,
        model_name=args.model,
        seeds=args.seeds,
        output_dir=output_dir,
    )
    print("\n=== Benchmark Comparison Results ===")
    print(json.dumps(results, indent=2))


def cmd_ablation(args):
    """Executes the 7-variant component ablation suite."""
    eval_data = []
    if args.dataset and os.path.exists(args.dataset):
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    eval_data.append(json.loads(line))
    else:
        eval_data = [
            {"problem": "Calculate 25 * 25.", "answer": "625"},
            {"problem": "Solve 3*x - 9 = 0.", "answer": "3"},
        ]

    output_dir = args.output_dir or os.path.join(BASE_DIR, "outputs", "ablations")
    results = run_ablation_suite(eval_data, backend=args.backend, output_dir=output_dir)
    print("\n=== Component Ablation Suite Results ===")
    print(json.dumps(results, indent=2))


def cmd_run(args):
    """Runs a single deliberation problem."""
    client = LLMClient(backend=args.backend, model_name=args.model)
    meta = MetaThinkingAgent(client)
    reasoner = ReasoningAgent(client)

    runner = DeliberationRunner(
        meta_agent=meta,
        reasoning_agent=reasoner,
        mode=args.mode,
        max_turns=args.max_turns,
        checkpoint_window_k=args.k,
    )

    logger.info("Solving problem in mode '%s': %s", args.mode, args.problem)
    res = runner.run_problem(args.problem, ground_truth=args.ground_truth)

    print("\n" + "=" * 60)
    print(f"Problem:        {args.problem}")
    print(f"Ground Truth:   {args.ground_truth}")
    print(f"Predicted:      {res['final_answer']}")
    print(f"Correct:        {res['is_correct']}")
    print(f"Turns Used:     {res['turns_used']}")
    print(f"Actions Taken:  {', '.join(res['actions_taken'])}")
    print(f"Tokens Gen/Dis: {res['tokens_generated']} / {res['tokens_discarded']}")
    print("=" * 60)


def cmd_train(args):
    """Collects trajectories and trains the lightweight controller."""
    client = LLMClient(backend=args.backend, model_name=args.model)
    meta = MetaThinkingAgent(client)
    reasoner = ReasoningAgent(client)
    runner = DeliberationRunner(meta, reasoner, mode="retrace")

    data = [
        {"problem": "What is 10 + 20?", "answer": "30"},
        {"problem": "Calculate 12 * 11.", "answer": "132"},
        {"problem": "Solve 3*x = 18.", "answer": "6"},
    ]
    log_dir = os.path.join(BASE_DIR, "outputs", "logs")
    collector = TrajectoryCollector(runner, log_dir=log_dir)
    collector.collect_dataset_rollouts(data, output_filename="train_traces.jsonl")

    trainer = ControllerTrainer(epochs=args.epochs, learning_rate=args.lr)
    traj_path = os.path.join(log_dir, "train_traces.jsonl")
    save_path = os.path.join(BASE_DIR, "outputs", "controller_policy.json")
    train_res = trainer.train_on_trajectories(traj_path, model_save_path=save_path)
    print("\n=== Controller Training Summary ===")
    print(json.dumps(train_res, indent=2))


def cmd_serve(args):
    """Starts the web dashboard."""
    from frontend.server import start_server
    start_server(host=args.host, port=args.port)


def main():
    parser = argparse.ArgumentParser(description="ReTrace-MAMR Master Research CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # test
    subparsers.add_parser("test", help="Run automated test suite")

    # reproduce
    rep_parser = subparsers.add_parser("reproduce", help="Run baseline reproduction experiments")
    rep_parser.add_argument("--backend", default="mock", choices=["mock", "api", "huggingface"])
    rep_parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    rep_parser.add_argument("--dataset", default=None)
    rep_parser.add_argument("--output_dir", default=None)
    rep_parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])

    # ablation
    abl_parser = subparsers.add_parser("ablation", help="Run component ablation experiments")
    abl_parser.add_argument("--backend", default="mock", choices=["mock", "api", "huggingface"])
    abl_parser.add_argument("--dataset", default=None)
    abl_parser.add_argument("--output_dir", default=None)

    # run
    run_parser = subparsers.add_parser("run", help="Run deliberation on a single problem")
    run_parser.add_argument("--problem", required=True)
    run_parser.add_argument("--ground_truth", default=None)
    run_parser.add_argument("--mode", default="retrace", choices=["single", "rema", "dr_mamr", "always_restart", "always_rollback_1", "retrace"])
    run_parser.add_argument("--k", type=int, default=3)
    run_parser.add_argument("--max_turns", type=int, default=6)
    run_parser.add_argument("--backend", default="mock", choices=["mock", "api", "huggingface"])
    run_parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")

    # train
    train_parser = subparsers.add_parser("train", help="Train the recovery controller")
    train_parser.add_argument("--epochs", type=int, default=15)
    train_parser.add_argument("--lr", type=float, default=0.01)
    train_parser.add_argument("--backend", default="mock")
    train_parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")

    # serve
    srv_parser = subparsers.add_parser("serve", help="Start the interactive web dashboard")
    srv_parser.add_argument("--host", default="127.0.0.1")
    srv_parser.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()

    if args.command == "test":
        cmd_test()
    elif args.command == "reproduce":
        cmd_reproduce(args)
    elif args.command == "ablation":
        cmd_ablation(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "serve":
        cmd_serve(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

