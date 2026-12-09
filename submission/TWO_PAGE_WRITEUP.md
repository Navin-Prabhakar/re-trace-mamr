# ReTrace-MAMR: Selective Recovery for Multi-Agent Reasoning

**BTP-MBA Project | Two-page write-up | 9 December 2026**

## Motivation and research gap

The base paper, Dr. MAMR (Zhang et al., ICLR 2026), addresses lazy-agent behavior in multi-agent reasoning and uses a verifiable full-restart action. A full restart can discard valid reasoning together with a faulty suffix. ReTrace-MAMR studies a project-level extension: retain a bounded set of verified intermediate checkpoints and select a more localized correction when later reasoning is unreliable. This is not a reproduction of the base paper’s training algorithm, and current results do not establish an improvement at benchmark scale.

## Problem and proposed method

Given a multi-turn reasoning trajectory, choose among continue, revise-last, rollback, full restart, or finish using observable trajectory signals. A meta-thinking role tracks subgoals while a reasoning role produces candidate steps. Verification and feature extraction record answer stability, disagreement, causal proxy, confidence, checkpoint eligibility, and token budget. A bounded episodic buffer stores eligible checkpoints; a recovery policy selects an action and replay reconstructs the retained context. Qwen2.5-3B-Instruct remained frozen in the saved benchmark runs; a small MLP recovery controller is trained offline. Deterministic checks do not guarantee semantic correctness.

**Three contributions.** (1) Bounded episodic memory with verification metadata. (2) Fine-grained recovery and suffix replay that can retain earlier work. (3) A project scaffold with event logs, baseline comparisons, component ablations, controller artifacts, and result visualizations. Contribution 3 is infrastructure, not a demonstrated performance gain.

![ReTrace-MAMR architecture](figures/07_architecture.png)

## Experimental setup

The repository implements nine phases spanning the model interface, two-role reasoning, feature collection, episodic memory, verification, recovery/replay, trajectory collection, controller training, and evaluation. The Phase 9 benchmark uses Qwen2.5-3B-Instruct with a 4-turn and 4096-token budget. It evaluates 25 GSM8K questions with seeds 42, 123, and 456; K=3 for the full ReTrace condition. The Phase 9 record names PARAM Rudra and reports CUDA available (SLURM logs observed during execution showed NVIDIA A100 80GB PCIe, 81,920 MiB), though the saved repository snapshot does not preserve `logs/slurm/`, CPU/RAM, driver, or decoding parameters. Controller metadata records Python 3.10.13 and PyTorch 2.2.1.

The newly retrained MLP has hidden dimensions [32,16], ReLU, dropout 0.2; seed 42; CPU training; 36 epochs; best epoch 26. Metadata reports 273 train, 45 validation, and 64 test examples (382 total). The underlying split files are absent. Validation accuracy and macro-F1 are reported as 1.00 on 45 examples, but validation includes only CONTINUE (5), REVISE_LAST (10), FULL_RESTART (4), and FINISH (26); all rollback classes have zero support. No test metrics are saved. The saved Phase 9 benchmark used an earlier checkpoint.

## Preliminary results

| Method | Pass@1 mean ± std | Recovery success | Avg. tokens |
|---|---:|---:|---:|
| Dr. MAMR-style restart | 0.893 ± 0.023 | 0.000 | 497 |
| Heuristic controller | 0.880 ± 0.040 | 0.500 | 784 |
| Always rollback-1 | 0.933 ± 0.046 | 0.932 | 1,979 |
| Older learned controller | 0.867 ± 0.061 | 0.000 | 1,948 |
| Full ReTrace K=3 ablation | 0.907 ± 0.046 | 0.822 | 966 |

These are 25-question GSM8K aggregates over three seeds, recorded before the Dec 9 controller retrain. Always rollback-1 has the highest listed Pass@1 but uses substantially more tokens. The heuristic does not exceed the Dr. MAMR-style row. The older learned controller has no recovery events in the main table. In ablations, removing verification (0.920) and increasing memory to K=5 (0.933) both exceed full K=3 (0.907), so component effectiveness is not established. A saved discarded-token ratio of 1.3003 for full restart also needs auditing before being interpreted as a percentage.

For context, the base paper’s 3B-model Table 11 reports 85.37% GSM8K Pass@1 for Dr. MAMR. The local full K=3 point estimate is 90.67%, but the comparison is not controlled: the local run uses only 25 questions and a frozen backbone, while the paper uses its own trained model and evaluation protocol. It is not evidence that this project outperforms the paper.

![Saved GSM8K Pass@1 comparison](figures/01_accuracy_comparison.png)

## Current status and conclusion

The updated Phase 6 log contains 829 action events across 230 trajectory identifiers, but no dataset label; these cannot be claimed as MATH-500 trajectories from the JSONL alone. The owner reports MATH-500 Phase 9 evaluation is still queued on PARAM Rudra. The workspace contains the MATH-500 test file, updated Phase 6 log, and retrained controller, but no Phase 9 MATH-500 result table, raw evaluation, or scheduler-status record. Two or three additional comparable dataset results are also not saved. The read-only static results dashboard is deployed on Vercel at https://re-trace-mamr.vercel.app.

ReTrace-MAMR demonstrates an implemented selective checkpoint and recovery pipeline with preliminary GSM8K experiments. It does not yet show that the method outperforms the base paper. The new controller requires a class-complete, held-out test evaluation and a rerun in Phase 9. Next work is to synchronize MATH-500 outputs, evaluate more datasets under matched settings, audit raw metrics, record full hardware and decoding details, and report paired uncertainty, latency, and compute.

**Base reference:** Zhang et al., “Unlocking the Power of Multi-Agent LLM for Reasoning: From Lazy Agents to Deliberation,” ICLR 2026 (supplied base paper).
