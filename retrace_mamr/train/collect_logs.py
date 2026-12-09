"""Trajectory collection and retrospective recovery label generation."""

from typing import List, Dict, Any, Optional
import json
import os
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.agents.meta_thinker import MetaThinkingAgent
from retrace_mamr.agents.reasoner import ReasoningAgent
from retrace_mamr.agents.llm_client import LLMClient
from retrace_mamr.eval.math_eval import MathEvaluator


class TrajectoryCollector:
    """Collects multi-turn deliberation logs and assigns retrospective recovery labels."""

    def __init__(self, runner: DeliberationRunner, log_dir: str = "logs"):
        self.runner = runner
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

    def collect_dataset_rollouts(
        self,
        dataset: List[Dict[str, str]],
        output_filename: str = "trajectories.jsonl",
    ) -> List[Dict[str, Any]]:
        """Runs deliberation across dataset items and logs full traces with retrospective labels."""
        filepath = os.path.join(self.log_dir, output_filename)
        results = []

        with open(filepath, "w", encoding="utf-8") as f:
            for item in dataset:
                problem = item.get("problem", item.get("question", ""))
                ground_truth = item.get("answer", item.get("ground_truth", ""))

                rollout = self.runner.run_problem(problem, ground_truth)
                labeled_rollout = self._assign_retrospective_labels(rollout)

                f.write(json.dumps(labeled_rollout) + "\n")
                results.append(labeled_rollout)

        return results

    def _assign_retrospective_labels(self, rollout: Dict[str, Any]) -> Dict[str, Any]:
        """Derives optimal retrospective recovery label for each step in the trajectory.

        - If the trajectory was correct without recovery -> label is CONTINUE.
        - If an intermediate turn produced an invalid step or wrong sub-answer that later failed ->
          label is ROLLBACK_1 (or target checkpoint index).
        - If the entire approach was unrecoverable -> label is FULL_RESTART.
        """
        ground_truth = rollout.get("ground_truth")
        is_final_correct = rollout.get("is_correct", False)
        trajectory = rollout.get("trajectory", [])

        labeled_steps = []
        for step in trajectory:
            turn = step["turn"]
            v_passed = step["verification"]["verification_passed"]
            reason_out = step["reasoner_output"]
            curr_ans = MathEvaluator.extract_boxed_answer(reason_out)

            optimal_action = "CONTINUE"
            if not is_final_correct:
                if not v_passed:
                    optimal_action = "ROLLBACK_1" if turn > 1 else "REVISE_LAST"
                elif curr_ans and ground_truth and not MathEvaluator.is_math_equivalent(curr_ans, ground_truth):
                    optimal_action = "ROLLBACK_1" if turn > 1 else "FULL_RESTART"
            else:
                if "[FINISH]" in step.get("meta_directive", ""):
                    optimal_action = "FINISH"

            labeled_steps.append({
                **step,
                "retrospective_optimal_action": optimal_action,
            })

        rollout["labeled_trajectory"] = labeled_steps
        return rollout


if __name__ == "__main__":
    from phase7 import main

    raise SystemExit(main())

