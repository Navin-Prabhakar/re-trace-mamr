# ReTrace-MAMR: Progress and Evidence Status

**Status snapshot:** 9 December 2026  
**Overall:** Core pipeline implemented; evaluation and submission evidence remain incomplete.

## What changed in the latest workspace update

- Controller checkpoint and metadata refreshed: 382 examples reported, split 273 train / 45 validation / 64 test; 36 epochs; best epoch 26; CPU; seed 42.
- Saved best validation metrics are accuracy, macro precision, macro recall, and macro-F1 of 1.00 on 45 examples.
- Validation supports only four actions: CONTINUE (5), REVISE_LAST (10), FULL_RESTART (4), FINISH (26). All three rollback classes have zero validation support. The dataset split files are absent; no test metrics or predictions are saved.
- Phase 6 `recovery_events.jsonl` now has 829 action events over 230 trajectory identifiers. It has no dataset/benchmark field and does not establish a MATH-500 trajectory count.
- Phase 9 GSM8K aggregates remain from the older checkpoint: 25 questions × 3 seeds. No saved rerun with the new controller exists.

## Completed and saved

- Nine-phase implementation scaffold for two-role reasoning, state features, checkpoint memory, verification, recovery/replay, event collection, controller training, and evaluation.
- Frozen Qwen2.5-3B-Instruct Phase 9 GSM8K comparison, 25 questions per seed, seeds 42/123/456; aggregate tables, raw logs, and plots are present.
- Component ablations for verification, causal feature, disagreement, token cost, memory capacity, and controller variant.
- Newly retrained controller model, training history, metadata, and validation metrics.
- Evidence-corrected frontend and deployed static read-only website at https://re-trace-mamr.vercel.app (serving Phase 6 event counts, retrained Phase 8 controller metrics, and saved GSM8K Phase 9 aggregates).
- The detailed report, two-page write-up, PDFs, figures, and submission ZIP have been refreshed from the current workspace artifacts.

## Measured GSM8K snapshot (pre-retraining)

| Method | Pass@1 mean ± std | Recovery success | Avg. tokens |
|---|---:|---:|---:|
| Dr. MAMR-style restart | 0.893 ± 0.023 | 0.000 | 497 |
| Heuristic controller | 0.880 ± 0.040 | 0.500 | 784 |
| Always rollback-1 | 0.933 ± 0.046 | 0.932 | 1,979 |
| Older learned controller | 0.867 ± 0.061 | 0.000 | 1,948 |
| Full ReTrace K=3 ablation | 0.907 ± 0.046 | 0.822 | 966 |

These are exploratory aggregates on a small subset. Always rollback-1 has higher token use. Ablations are mixed: removing verification and K=5 are numerically above full K=3. The figures do not establish that ReTrace-MAMR beats the base paper.

## In progress or missing

1. **MATH-500:** The owner reports that the run is in progress. `data/math500_test.jsonl` exists, but no Phase 9 MATH-500 outputs or scheduler-status record are present in the checked workspace. Phase 6 event data cannot be assigned to this dataset because it has no dataset field.
2. **Controller evaluation:** Run the new checkpoint on its held-out test split, save predictions/metrics, include all action classes in evaluation, and package the split data or reproducible split-generation source.
3. **Benchmark rerun and breadth:** Rerun GSM8K with the new checkpoint; finish MATH-500; add two or three similar datasets as requested. Current results cover only the small GSM8K subset.
4. **Experimental audit:** Resolve the discarded-token ratio definition (saved full-restart aggregate is 1.3003); record paired item-level outcomes, decoding settings, exact hardware allocation, software/driver versions, latency, and compute.
5. **Deployment:** Completed — read-only static results dashboard is deployed at https://re-trace-mamr.vercel.app (local interactive inference UI remains separate via `python -m frontend.server`).

## Submission interpretation

Present the project as a substantial implementation with preliminary results. Report the new 1.00 validation score only with its 45-example size and missing rollback-class support; do not call it test accuracy. Label the old controller GSM8K result as pre-retraining. Do not claim MATH-500 results, dataset-specific Phase 6 counts, or superiority over the base paper until corresponding auditable artifacts are saved.

See `DETAILED_PROJECT_REPORT.md` (and `COMPLETE_PROJECT_REPORT.md`) for the full methodology, results, architecture, setup, limitations, and next steps.
