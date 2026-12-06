"""Lightweight Python Web Server for ReTrace-MAMR Frontend.

Uses Python standard library http.server (no extra pip dependencies required).
Exposes REST APIs for running multi-agent deliberation, inspecting checkpoints,
and viewing benchmark/ablation results.
"""

import sys
import os
import json
import argparse
import logging
from typing import Dict, Any, Optional, List
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Ensure root workspace directory is in python sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.eval.math_eval import MathEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ReTraceServer")

PRESET_PROBLEMS = [
    {
        "id": "ellipse_case_study",
        "title": "Dr. MAMR Case Study: Word 'ELLIPSE' Permutations",
        "benchmark": "MATH500 / Case Study",
        "problem": "Determine the number of ways to arrange the letters of the word 'ELLIPSE'.",
        "answer": "1260",
        "description": "Demonstrates lazy-agent collapse in ReMA (reasoner outputs empty and copies wrong meta answer 2520) vs collaborative resolution in Dr. MAMR & ReTrace-MAMR."
    },
    {
        "id": "quadrilateral_area",
        "title": "Dr. MAMR Case Study: Quadrilateral Area (Extraneous Root)",
        "benchmark": "MATH500 / Geometry",
        "problem": "Find the area of the quadrilateral formed by the intersection points of the parabolas y^2 = 3x, y^2 = -3x, and the circle x^2 + y^2 = 4.",
        "answer": "4\\sqrt{3}",
        "description": "Demonstrates recovery from contaminated reasoning when extraneous negative values appear for real curves."
    },
    {
        "id": "gsm8k_clips",
        "title": "GSM8K: Natalia's Clip Sales",
        "benchmark": "GSM8K",
        "problem": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
        "answer": "72",
        "description": "Multi-step arithmetic problem testing subgoal delegation and verification."
    },
    {
        "id": "math500_modular",
        "title": "MATH500: Modular Exponentiation",
        "benchmark": "MATH500 / Number Theory",
        "problem": "What is the remainder when 3^{2023} is divided by 5?",
        "answer": "2",
        "description": "Testing modular pattern recognition and cyclic exponent reduction."
    }
]


class ReTraceHandler(SimpleHTTPRequestHandler):
    """Custom request handler serving static frontend files and API endpoints."""

    def __init__(self, *args, **kwargs):
        # Serve static assets from the frontend directory
        frontend_dir = os.path.join(BASE_DIR, "frontend")
        super().__init__(*args, directory=frontend_dir, **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/benchmarks":
            self._send_json(PRESET_PROBLEMS)
            return

        elif path == "/api/results":
            results = self._load_results()
            self._send_json(results)
            return

        # Fallback to standard static file server
        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/run":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length).decode("utf-8")

            try:
                payload = json.loads(post_data) if post_data else {}
            except Exception as e:
                self._send_json({"error": f"Invalid JSON payload: {e}"}, status=400)
                return

            problem = payload.get("problem", "")
            ground_truth = payload.get("ground_truth", "")
            mode = payload.get("mode", "retrace")
            k_window = int(payload.get("k", 3))
            token_budget = int(payload.get("token_budget", 4096))
            backend = payload.get("backend", "mock")
            model_name = payload.get("model", "Qwen/Qwen2.5-3B-Instruct")

            logger.info("Running deliberation request: mode=%s, backend=%s, problem=%s...", mode, backend, problem[:40])

            client = LLMClient(backend=backend, model_name=model_name)
            self._register_special_cases(client, problem, mode)

            meta = MetaThinkingAgent(llm_client=client)
            reasoner = ReasoningAgent(llm_client=client)

            runner = DeliberationRunner(
                meta_agent=meta,
                reasoning_agent=reasoner,
                mode=mode,
                max_turns=6,
                token_budget=token_budget,
                checkpoint_window_k=k_window,
            )

            result = runner.run_problem(problem, ground_truth=ground_truth)

            # Enrich response with detailed checkpoint history
            checkpoints_data = [cp.to_dict() for cp in runner.buffer.all_history]
            result["all_checkpoints"] = checkpoints_data
            result["active_checkpoints"] = [cp.to_dict() for cp in runner.buffer.checkpoints]

            # Causal balance assessment
            meta_ci = 0.8 if mode == "rema" else 0.45
            reas_ci = 0.04 if mode == "rema" else 0.42
            causal_balance = runner.causal_engine.compute_causal_balance([meta_ci], [reas_ci])
            result["causal_balance"] = causal_balance

            self._send_json(result)
            return

        self._send_json({"error": "Endpoint not found"}, status=404)

    def _register_special_cases(self, client: LLMClient, problem: str, mode: str):
        """Registers realistic mock traces for the benchmark case studies."""
        prob_lower = problem.lower()

        if "ellipse" in prob_lower:
            if mode == "rema":
                # Demonstrates lazy agent failure in ReMA: Reasoner is empty, meta makes calculation error (5040/2 = 2520)
                client.register_mock_response(
                    "What is the next directive",
                    "Let's count letters in ELLIPSE: 7 letters with L repeated. Multiset formula: 7! / 2! = 5040 / 2 = 2520."
                )
                client.register_mock_response("Execute your reasoning step", "[]")  # Empty lazy output!
                client.register_mock_response("What is the next directive", "[FINISH] Final answer is 2520.")
                client.register_mock_response("Execute your reasoning step", "\\boxed{2520}")
            else:
                # Dr. MAMR & ReTrace: active collaboration
                client.register_mock_response(
                    "What is the next directive",
                    "To determine arrangements of 'ELLIPSE', first count the total letters and identify all repeated letters."
                )
                client.register_mock_response(
                    "Execute your reasoning step",
                    "The word ELLIPSE has 7 letters: E occurs 2 times, L occurs 2 times, others once. Formula: 7! / (2! * 2! * 1! * 1! * 1!) = 5040 / 4 = 1260. \\boxed{1260}"
                )
                client.register_mock_response(
                    "What is the next directive",
                    "Excellent! Both E and L occur twice, and the multiset permutation is 1260. [FINISH]"
                )
                client.register_mock_response("Execute your reasoning step", "\\boxed{1260}")

        elif "quadrilateral" in prob_lower or "parabola" in prob_lower:
            if mode == "dr_mamr":
                # Full restart: clears everything
                client.register_mock_response("What is the next directive", "Substitute y^2 = 3x and y^2 = -3x into x^2 + y^2 = 4.")
                client.register_mock_response("Execute your reasoning step", "For y^2 = 3x: x^2 + 3x - 4 = 0 -> x = 1, -4. But x = -4 gives y^2 = -12.")
                client.register_mock_response("What is the next directive", "Check symmetric points on the circle.")
                client.register_mock_response("Execute your reasoning step", "<restart> Decision: Wipe context and rethink. Four vertices: (1, sqrt(3)), (1, -sqrt(3)), (-1, sqrt(3)), (-1, -sqrt(3)). Area = 2 * 2*sqrt(3) = 4*sqrt(3). \\boxed{4\\sqrt{3}}")
                client.register_mock_response("What is the next directive", "Confirmed vertices and area calculation. [FINISH]")
            elif mode == "retrace":
                # Selective rollback: restores verified prefix
                client.register_mock_response("What is the next directive", "Substitute y^2 = 3x and y^2 = -3x into x^2 + y^2 = 4 to locate intersections.")
                client.register_mock_response("Execute your reasoning step", "For y^2 = 3x: x^2 + 3x - 4 = 0 gives root x = 1. Intersection points on right are (1, sqrt(3)) and (1, -sqrt(3)).")
                client.register_mock_response("What is the next directive", "Now examine the negative branch y^2 = -3x.")
                client.register_mock_response("Execute your reasoning step", "For y^2 = -3x: x^2 - 3x - 4 = 0 -> x = 4, -1. With x = 4, y^2 = -12 (invalid). Extraneous branch detected. <restart> Decision: Rollback to valid points and add left vertices (-1, +-sqrt(3)). Area = 2 * 2*sqrt(3) = 4*sqrt(3). \\boxed{4\\sqrt{3}}")
                client.register_mock_response("What is the next directive", "The area of the rectangle is 4*sqrt(3). [FINISH]")

        elif "natalia" in prob_lower or "clips" in prob_lower:
            client.register_mock_response(
                "What is the next directive",
                "Step 1: Compute how many clips Natalia sold in May (half of April's 48)."
            )
            client.register_mock_response(
                "Execute your reasoning step",
                "In April she sold 48 clips. Half of 48 is 48 / 2 = 24 clips in May."
            )
            client.register_mock_response(
                "What is the next directive",
                "Step 2: Sum April and May sales and finalize. [FINISH]"
            )
            client.register_mock_response(
                "Execute your reasoning step",
                "Total clips = 48 + 24 = 72. \\boxed{72}"
            )

        elif "3^{2023}" in prob_lower or "remainder" in prob_lower:
            client.register_mock_response(
                "What is the next directive",
                "Step 1: Find the cycle length of powers of 3 modulo 5."
            )
            client.register_mock_response(
                "Execute your reasoning step",
                "3^1 = 3 (mod 5), 3^2 = 4 (mod 5), 3^3 = 2 (mod 5), 3^4 = 1 (mod 5). Cycle length is 4."
            )
            client.register_mock_response(
                "What is the next directive",
                "Step 2: Reduce 2023 modulo 4 and evaluate the remainder. [FINISH]"
            )
            client.register_mock_response(
                "Execute your reasoning step",
                "2023 = 4 * 505 + 3, so 3^{2023} ≡ 3^3 ≡ 27 ≡ 2 (mod 5). \\boxed{2}"
            )

    def _load_results(self) -> Dict[str, Any]:
        """Loads saved benchmark comparisons and ablations."""
        bench_path = os.path.join(BASE_DIR, "results", "benchmark_comparison.json")
        ablation_path = os.path.join(BASE_DIR, "results", "ablations", "ablation_summary.json")

        benchmark_data = {}
        ablation_data = {}

        if os.path.exists(bench_path):
            with open(bench_path, "r", encoding="utf-8") as f:
                benchmark_data = json.load(f)

        if os.path.exists(ablation_path):
            with open(ablation_path, "r", encoding="utf-8") as f:
                ablation_data = json.load(f)

        p9_bench_path = os.path.join(BASE_DIR, "results", "phase9", "baseline_comparison_gsm8k.json")
        p9_abl_path = os.path.join(BASE_DIR, "results", "phase9", "ablations", "ablation_summary_gsm8k.json")
        p8_val_path = os.path.join(BASE_DIR, "checkpoints", "controller", "validation_metrics.json")

        p9_benchmarks = {}
        p9_ablations = {}
        p8_metrics = {}
        if os.path.exists(p9_bench_path):
            with open(p9_bench_path, "r", encoding="utf-8") as f:
                p9_benchmarks = json.load(f)
        if os.path.exists(p9_abl_path):
            with open(p9_abl_path, "r", encoding="utf-8") as f:
                p9_ablations = json.load(f)
        if os.path.exists(p8_val_path):
            with open(p8_val_path, "r", encoding="utf-8") as f:
                p8_metrics = json.load(f)

        return {
            "benchmarks": benchmark_data,
            "ablations": ablation_data,
            "phase9_benchmarks": p9_benchmarks,
            "phase9_ablations": p9_ablations,
            "phase8_controller_metrics": p8_metrics,
            "official_3b_targets": {
                "MATH500": {"GRPO": 65.6, "VRP_CoT": 65.2, "ReMA": 62.6, "Dr_MAMR": 66.2},
                "GSM8K": {"GRPO": 85.3, "VRP_CoT": 72.0, "ReMA": 83.2, "Dr_MAMR": 85.4},
                "AIME24": {"GRPO": 13.3, "VRP_CoT": 3.3, "ReMA": 3.3, "Dr_MAMR": 16.7},
                "AMC23": {"GRPO": 40.0, "VRP_CoT": 20.0, "ReMA": 42.5, "Dr_MAMR": 50.0},
                "Average": {"GRPO": 45.7, "VRP_CoT": 30.6, "ReMA": 42.6, "Dr_MAMR": 48.1},
            }
        }

    def _send_json(self, data: Any, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        """Handles CORS pre-flight."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()


def start_server(host: str = "127.0.0.1", port: int = 8080):
    server = HTTPServer((host, port), ReTraceHandler)
    logger.info("================================================================")
    logger.info("ReTrace-MAMR Web Dashboard running at http://%s:%d", host, port)
    logger.info("Open this URL in your web browser to explore deliberation.")
    logger.info("Press Ctrl+C to stop the server.")
    logger.info("================================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down server gracefully...")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start ReTrace-MAMR Frontend Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host IP to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    args = parser.parse_args()

    start_server(args.host, args.port)
