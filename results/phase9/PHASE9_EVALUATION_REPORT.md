# Phase 9 Evaluation Report: ReTrace-MAMR

## A. Experimental Setup
- **Dataset:** `gsm8k` (25 problems)
- **Base Model:** `/scratch/navinp_iitp/models/Qwen2.5-3B-Instruct` (`backend=huggingface`)
- **Seeds:** `[42, 123, 456]`
- **Learned Controller Status:** `LOADED:checkpoints/controller`
- **Environment:** `{'note': '25-problem GSM8K x 3 seeds'}`

## B. Main Baseline & Controller Results
| Method | Pass@1 (Mean ± Std) | Recovery Success | Avg Tokens | Discarded Ratio | Full Restarts | Rollbacks | Invalid Rollback Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rema` | 0.8133 ± 0.0833 | 0.0 | 1941.5333 | 0.0 | 0.0 | 0.0 | 0.0 |
| `dr_mamr_restart` | 0.8 ± 0.0 | 0.0 | 495.88 | 0.0079 | 0.3333 | 0.0 | 0.0 |
| `continue_only` | 0.8667 ± 0.0231 | 0.0 | 985.0667 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_revise` | 0.8667 ± 0.0231 | 0.8667 | 1498.44 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_rollback_1` | 0.84 ± 0.0693 | 0.3333 | 1900.56 | 0.0038 | 0.0 | 0.3333 | 0.0 |
| `full_restart` | 0.8133 ± 0.1007 | 0.8133 | 1441.1067 | 0.6663 | 50.0 | 0.0 | 0.0 |
| `heuristic` | 0.8533 ± 0.0231 | 0.8487 | 1882.4667 | 0.4995 | 48.6667 | 0.0 | 0.0 |
| `learned_controller` | 0.8533 ± 0.0231 | 0.8533 | 1982.8133 | 0.2475 | 25.0 | 0.0 | 0.0 |

## D. Statistical Analysis
```json
{'full_restart_vs_heuristic_seed0': {'n_pairs': 25, 'mean_diff_b_minus_a': -0.04, 't_statistic': -1.0, 'discordant_a0_b1': 0, 'discordant_a1_b0': 1, 'mcnemar_chi2': 0.0}}
```

## E. Generated Artifacts
### Tables
- `results/phase9/tables/main_baseline_comparison.csv`
### Plots
- `results/phase9/plots/01_accuracy_comparison.svg`
- `results/phase9/plots/02_token_cost_comparison.svg`
- `results/phase9/plots/03_recovery_success_comparison.svg`
- `results/phase9/plots/04_discarded_token_ratio.svg`
- `results/phase9/plots/05_restart_vs_rollback.svg`

## F. Limitations & Research Integrity Notes
- All metrics above are computed directly from raw JSON experiment records in `results/phase9/raw/`.
- Any method whose required Phase 8 checkpoint was missing is explicitly marked `NOT EVALUATED`.
- Mock-backend smoke runs test pipeline integrity only and must not be reported as `Qwen2.5-3B-Instruct` benchmark performance.
