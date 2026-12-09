# ReTrace-MAMR: Detailed Project Report and Evidence Status

**Project:** Selective Rollback and Verified Episodic Memory for Multi-Agent Reasoning  
**Base paper:** Z. Zhang et al., “Unlocking the Power of Multi-Agent LLM for Reasoning: From Lazy Agents to Deliberation” (Dr. MAMR), ICLR 2026  
**Status snapshot:** 9 December 2026  
**Research status:** Implemented at constrained scale; benchmark evidence is preliminary.

## Abstract

ReTrace-MAMR extends a two-role, multi-agent reasoning loop with a bounded buffer of candidate reasoning checkpoints and a recovery policy. When a later reasoning step appears unreliable, the system can continue, revise the latest step, roll back a limited suffix, restart from the beginning, or finish. The repository contains the multi-phase implementation, recovery-event logs, an offline-trained MLP controller, a small GSM8K comparison, ablations, and a read-only results dashboard. The newest controller metadata reports 382 examples, split into 273 training, 45 validation, and 64 test examples, and best validation macro-F1 of 1.00 at epoch 26 of 36. This score covers only four classes in validation; the three rollback classes have zero support. The split files and held-out test metrics are absent. The GSM8K evaluation predates this retraining and must not be presented as an evaluation of the new checkpoint. The owner reports that MATH-500 work is in progress, but no Phase 9 MATH-500 result or scheduler record is present in the workspace snapshot. Consequently, the project demonstrates a substantial implementation and preliminary experiments, not a proven improvement over the base paper.

## 1. Research gap in the base paper

Dr. MAMR addresses lazy-agent behavior in multi-agent reasoning using turn-debiased optimization, a causal-influence credit signal, and a verifiable reward for a full-restart action. A full restart is coarse: it can discard earlier useful work together with a faulty suffix. ReTrace-MAMR investigates whether a small memory of verified intermediate states can enable more localized correction and reduce unnecessary recomputation.

This is a project-level extension, not a replication of the base paper’s training algorithm. In particular, this repository does not show the base paper’s matched training procedure or model optimization. The current results do not establish that selective rollback is more accurate or efficient at benchmark scale.

## 2. Problem statement

Given a multi-turn reasoning trajectory, select a recovery action using observable state features so that an unreliable suffix can be corrected while useful earlier reasoning is retained. The policy operates within a bounded turn, token, and checkpoint budget and must not use the benchmark’s gold answer at inference time.

## 3. Three major contributions

1. **Bounded episodic checkpoint memory.** The implementation stores eligible intermediate states with verification and confidence metadata, subject to a configurable capacity.
2. **Selective recovery and replay.** The action space supports continue, revise-last, rollback, full restart, and finish. Replay reconstructs context after the selected recovery point and removes the suffix beyond it.
3. **Experimental and inspection scaffold.** The project includes trajectory/event recording, controller training code and checkpoint, fixed and rule-based policy comparisons, component ablations, aggregate plots, and a read-only results interface. This is a reproducibility contribution; it is not evidence of a performance gain by itself.

## 4. Proposed methodology

The pipeline uses a meta-thinking role to propose/monitor subgoals and a reasoning role to produce candidate steps. A verifier and feature extractor record observable signals such as answer stability, disagreement, causal proxy, checkpoint status, confidence, turn count, and token use. Eligible states enter a bounded memory buffer. A controller chooses an action; the replay layer either continues, edits the latest turn, resumes from an earlier checkpoint, restarts, or terminates. The final answer is evaluated against the benchmark target.

The backbone is Qwen2.5-3B-Instruct and remained frozen in the saved Phase 9 evaluation. The trained component is a small MLP recovery controller, not a fine-tuned Qwen model. Deterministic answer/format checks do not guarantee semantic correctness. The implementation’s causal feature is a proxy and should not be described as the base paper’s causal-influence estimator without a method-level equivalence demonstration.

![Proposed ReTrace-MAMR architecture](figures/07_architecture.png)

### Development phases represented in the repository

The project is organized as nine phases: model/data interface; two-role reasoning loop; causal/state feature collection; episodic checkpoint memory; verification; recovery and replay; trajectory collection; controller training; and benchmark/ablation evaluation. The artifacts currently synchronized provide evidence of implementation across these stages, but they do not mean every requested benchmark experiment is complete.

## 5. Experimental setup

| Component | Saved evidence |
|---|---|
| Base model | Qwen2.5-3B-Instruct through the Hugging Face backend in Phase 9; frozen during reported evaluation |
| Phase 9 dataset | GSM8K test subset, 25 questions per seed; seeds 42, 123, and 456 |
| Phase 9 configuration | Reported budget: four turns and 4096 tokens; memory K=3 for the full ReTrace condition |
| Facility | PARAM Rudra is recorded as the execution environment; the Phase 9 environment record says CUDA was available |
| Exact hardware | Allocated GPU model, CPU model/count, RAM, driver, and per-run resource usage are not recorded in the saved report. Do not claim a specific GPU model from the facility name alone. |
| Software | Python 3.10.13 and PyTorch 2.2.1 are recorded in controller metadata. Exact Phase 9 Transformers, CUDA toolkit/driver, and decoding configuration are not captured in the report. |
| New controller | MLP, hidden dimensions [32,16], ReLU, dropout 0.2; seed 42; CPU; 36 epochs; selected at epoch 26 using validation macro-F1; balanced class weighting is recorded. |
| Controller data split | Metadata reports 273 train / 45 validation / 64 test = 382 examples. The underlying split files are not in the repository snapshot. |
| Controller validation | Accuracy, macro precision, macro recall, and macro-F1 each reported as 1.00 on 45 examples. Supports: CONTINUE 5, REVISE_LAST 10, FULL_RESTART 4, FINISH 26; ROLLBACK_1/2/3 each 0. |
| Controller test | A test split count (64) is recorded, but no test metrics or test predictions are saved. |
| Metrics | Pass@1, recovery success, average tokens, discarded-token ratio, restart/rollback counts, invalid rollback rate, and controller classification measures. |
| Other dataset files | GSM8K and MATH-500 JSONL files are present. No saved Phase 9 MATH-500 report/table/raw run is present. No DeepScaleR or AIME24 results are present. |

### Reproducibility and provenance limits

The controller metadata includes a dataset fingerprint and split counts, but not the examples needed to reproduce or audit those splits. The perfect validation score is therefore a recorded result, not an independently reproducible claim in this package. The validation split has no examples for three of seven actions, so the macro score does not demonstrate full action coverage. Test metrics are essential before reporting generalization. The GSM8K aggregate report identifies the model, seeds, and question count but omits exact decode settings and exact allocated hardware.

## 6. Phase 6 recovery-event collection

The latest `results/phase6/recovery_events.jsonl` contains **829 action events** across **230 unique trajectory identifiers**. The observed action counts are:

| Action | Events |
|---|---:|
| FINISH | 318 |
| FULL_RESTART | 202 |
| REVISE_LAST | 169 |
| CONTINUE | 119 |
| ROLLBACK_1 | 21 |

The log’s sample schema includes problem ID, trajectory ID, action, execution status, token counts, latency, feature values, and timestamp. It does not include a dataset/benchmark field. It therefore cannot substantiate claims that a specific number of these trajectories came from MATH-500. These event totals are collection counts, not benchmark accuracy or independent problem counts.

## 7. Phase 9 GSM8K results

The following are saved aggregate results for 25 questions across three seeds. They were produced **before the latest Dec 9 controller retraining**. “Mean ± std” is copied from the saved aggregate report; the report does not provide paired per-item significance for all comparisons.

### Main methods

| Method | Pass@1 mean ± std | Recovery success | Average tokens | Discarded-token ratio |
|---|---:|---:|---:|---:|
| ReMA-style | 0.880 ± 0.040 | 0.000 | 1940.1 | 0.000 |
| Dr. MAMR-style restart | 0.893 ± 0.023 | 0.000 | 496.5 | 0.000 |
| Continue only | 0.840 ± 0.069 | 0.000 | 879.5 | 0.000 |
| Always revise | 0.853 ± 0.023 | 0.853 | 1488.6 | 0.000 |
| Always rollback-1 | 0.933 ± 0.046 | 0.932 | 1978.7 | 0.980 |
| Full restart | 0.893 ± 0.061 | 0.893 | 1474.9 | 1.300 |
| Heuristic controller | 0.880 ± 0.040 | 0.500 | 783.9 | 0.010 |
| Learned controller (older checkpoint) | 0.867 ± 0.061 | 0.000 | 1947.9 | 0.000 |

The saved main table’s highest Pass@1 is always rollback-1, but it also uses substantially more tokens than the Dr. MAMR-style row. The heuristic matches the ReMA-style row numerically and is below the Dr. MAMR-style row in this small sample. The learned-controller row has no recovery actions in this run. None of these results supports a robust superiority claim.

The discarded-token-ratio aggregate exceeds 1.0 for full restart. Its definition or aggregation needs to be audited against item-level raw data before it is interpreted as a fraction or percentage. The dashboard labels it as a normalized aggregate and does not convert it into a percentage.

### Component ablations

| Variant | Pass@1 mean ± std | Recovery success | Average tokens |
|---|---:|---:|---:|
| Full ReTrace K=3 | 0.907 ± 0.046 | 0.822 | 966.4 |
| Without verification | 0.920 ± 0.000 | 0.333 | 845.6 |
| Without causal feature | 0.867 ± 0.023 | 1.000 | 908.4 |
| Without disagreement | 0.893 ± 0.061 | 0.600 | 869.3 |
| Memory K=1 | 0.920 ± 0.040 | 0.917 | 895.9 |
| Memory K=2 | 0.907 ± 0.046 | 0.600 | 809.6 |
| Memory K=5 | 0.933 ± 0.023 | 1.000 | 869.2 |
| Without token-cost signal | 0.907 ± 0.023 | 0.917 | 909.1 |
| Learned controller K=3 (older checkpoint) | 0.893 ± 0.023 | 0.000 | 1886.9 |

The ablations are exploratory and mixed. Removing verification and increasing memory to K=5 produce higher Pass@1 than full K=3 in this snapshot. These measurements do not demonstrate that each proposed component is necessary or beneficial. The subsets are small; paired item-level comparisons, uncertainty, and stable run provenance are needed.

![Phase 9 GSM8K accuracy comparison](figures/01_accuracy_comparison.png)

![Phase 9 component ablation Pass@1](figures/05_ablation_pass_at_1.png)

![Phase 9 average token cost](figures/02_token_cost_comparison.png)

## 8. Latest controller retraining: what changed

New files synchronized on Dec 9 are `checkpoints/controller/model.pt`, `controller_metadata.json`, `validation_metrics.json`, and `training_history.json`. Metadata reports seed 42, CPU training, 36 epochs, and best epoch 26 by validation macro-F1. Train/validation/test counts are 273/45/64. Recorded training class counts are FINISH 132, FULL_RESTART 72, REVISE_LAST 59, CONTINUE 10; validation counts are FINISH 26, REVISE_LAST 10, FULL_RESTART 4, CONTINUE 5. The test split contains FINISH 30, FULL_RESTART 20, REVISE_LAST 14, and no other classes.

At the selected epoch, saved validation metrics are accuracy 1.00, macro precision 1.00, macro recall 1.00, macro-F1 1.00, loss 0.0444 (45 examples). The class supports omit all three rollback actions. The new result should be described precisely as **reported validation performance on the represented classes**, not as 100% general accuracy or test performance. The split examples and 64-example test evaluation are missing. The newer checkpoint has not been evaluated in the saved Phase 9 GSM8K benchmark; the older controller’s GSM8K metrics above must not be attributed to it.

The training-curve figure below is generated from the saved epoch history and shows recorded train/validation metrics. It does not resolve the missing split/test artifacts.

![Controller training and validation history](figures/08_controller_training.png)

## 9. Proposed architecture

```text
Question
   ↓
Meta-thinking role → subgoal / progress signal
   ↓
Reasoning role → candidate reasoning turn
   ↓
Feature extraction + verification → confidence, disagreement, causal proxy,
                                     answer stability, budget, checkpoint status
   ↓
Bounded episodic memory → retain eligible intermediate checkpoints (K)
   ↓
Recovery policy → CONTINUE | REVISE_LAST | ROLLBACK | FULL_RESTART | FINISH
   ↓
Replay selected context → final answer → benchmark evaluator
```

The offline controller uses 20 raw features transformed into a standardized feature vector with missingness indicators (43 transformed features recorded in metadata). Feature schema, data splits, and controller test outputs should be packaged together for reproducibility.

## 10. Research integrity and limitations

- Evaluation is limited to a 25-question GSM8K subset over three seeds. This is not a full base-paper reproduction.
- The new controller’s split files and test metrics are absent; validation excludes all rollback classes.
- The GSM8K evaluation predates the new controller checkpoint.
- The Phase 6 log has no dataset label. It cannot support a MATH-500 trajectory count.
- The owner reports a MATH-500 run in progress, but no local Phase 9 MATH-500 outputs or scheduler-status record were found in this snapshot.
- The saved MATH-500 test file is not evidence of an evaluation. Requested 2–3 additional-dataset coverage is incomplete.
- Exact GPU allocation, CPU/RAM, CUDA driver/toolkit, model decoding parameters, and wall-clock/resource use are missing.
- Discarded-token ratios need item-level metric audit; one saved aggregate is greater than 1.
- Component ablation results are mixed and too small to demonstrate importance or generalization.
- No completed Vercel deployment or public URL is included. The checked-in site is a prepared static, read-only dashboard; it is not the local inference API.

## 11. Conclusion and next work

ReTrace-MAMR has progressed beyond a conceptual proposal: it has a multi-phase implementation, recovery/replay logic, saved Phase 6 events, a newly retrained controller checkpoint and history, three-seed GSM8K aggregates, component ablations, figures, and a read-only dashboard. The controller retraining is a new milestone, but its perfect validation score is incomplete evidence because class coverage is partial, split examples are unavailable, test metrics are missing, and the checkpoint has not been benchmarked.

The defensible conclusion is that selective checkpoint recovery and its experimental scaffold have been implemented, while their accuracy and cost advantage remain unproven. Next priorities are: (1) save controller split data and test predictions/metrics with all action classes represented; (2) rerun Phase 9 with the new checkpoint and fixed settings; (3) finish and synchronize MATH-500 evaluation outputs; (4) evaluate at larger scale on GSM8K and at least two additional comparable datasets; (5) audit discarded-token metrics from raw records; (6) record full hardware/software/decoding configuration; and (7) perform paired statistical analysis and expand component ablations.

## References

1. Z. Zhang et al. “Unlocking the Power of Multi-Agent LLM for Reasoning: From Lazy Agents to Deliberation.” ICLR 2026. Supplied base paper.
2. *Publication-Oriented B.Tech Research Project Guide: ReTrace-MAMR*, supplied project guide.
3. GSM8K benchmark; local project file `data/gsm8k_test.jsonl`.
4. MATH-500 benchmark; local project file `data/math500_test.jsonl`.
