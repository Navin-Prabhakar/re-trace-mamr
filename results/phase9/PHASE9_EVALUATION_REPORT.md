# Phase 9 Evaluation Report: ReTrace-MAMR

## A. Experimental Setup
- **Dataset:** `gsm8k` (3 problems)
- **Base Model:** `/scratch/navinp_iitp/models/Qwen2.5-3B-Instruct` (`backend=huggingface`)
- **Seeds:** `[42, 123, 456]`
- **Learned Controller Status:** `LOADED:checkpoints/controller`
- **Environment:** `{'python': '3.10.13', 'torch': '2.2.1', 'cuda_available': True, 'readiness': {'phase3_pipeline_ready': True, 'phase4_memory_ready': True, 'phase5_verifier_ready': True, 'phase6_recovery_ready': True, 'phase8_learned_controller_ready': True, 'learned_controller_dir': 'checkpoints/controller'}}`

## B. Main Baseline & Controller Results
| Method | Pass@1 (Mean ± Std) | Recovery Success | Avg Tokens | Discarded Ratio | Full Restarts | Rollbacks | Invalid Rollback Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rema` | 1.0 ± 0.0 | 0.0 | 1378.7767 | 0.0 | 0.0 | 0.0 | 0.0 |
| `dr_mamr_restart` | 1.0 ± 0.0 | 0.0 | 359.4433 | 0.0 | 0.0 | 0.0 | 0.0 |
| `continue_only` | 1.0 ± 0.0 | 0.0 | 835.5567 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_revise` | 1.0 ± 0.0 | 1.0 | 1110.7767 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_rollback_1` | 1.0 ± 0.0 | 0.0 | 1502.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `full_restart` | 1.0 ± 0.0 | 1.0 | 1149.11 | 0.6511 | 6.0 | 0.0 | 0.0 |
| `heuristic` | 1.0 ± 0.0 | 1.0 | 1483.8867 | 0.5082 | 6.0 | 0.0 | 0.0 |
| `learned_controller` | 1.0 ± 0.0 | 1.0 | 1528.5533 | 0.2858 | 3.0 | 0.0 | 0.0 |

## C. Ablation Results
| Ablation | Pass@1 (Mean ± Std) | Recovery Success | Discarded Ratio | Invalid Rollback Rate | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| `full_retrace_k3` | 1.0 ± 0.0 | 1.0 | 0.515 | 0.0 | 1533.5567 |
| `w_o_verification` | 1.0 ± 0.0 | 1.0 | 0.0 | 0.0 | 660.5533 |
| `w_o_causal_feature` | 1.0 ± 0.0 | 1.0 | 0.4864 | 0.0 | 1476.3333 |
| `w_o_disagreement` | 1.0 ± 0.0 | 1.0 | 0.4927 | 0.0 | 1614.6667 |
| `memory_k_1` | 1.0 ± 0.0 | 1.0 | 0.5033 | 0.0 | 1458.8867 |
| `memory_k_2` | 1.0 ± 0.0 | 1.0 | 0.4836 | 0.0 | 1513.1133 |
| `memory_k_5` | 1.0 ± 0.0 | 1.0 | 0.4932 | 0.0 | 1446.89 |
| `w_o_token_cost` | 1.0 ± 0.0 | 1.0 | 0.5137 | 0.0 | 1514.67 |
| `learned_controller_k3` | 1.0 ± 0.0 | 1.0 | 0.2409 | 0.0 | 1505.6667 |

## D. Statistical Analysis
```json
{'full_restart_vs_heuristic_seed0': {'n_pairs': 3, 'mean_diff_b_minus_a': 0.0, 't_statistic': 0.0, 'discordant_a0_b1': 0, 'discordant_a1_b0': 0, 'mcnemar_chi2': None}}
```

## E. Generated Artifacts
### Tables
- `results/phase9/tables/main_baseline_comparison.csv`
- `results/phase9/tables/ablation_comparison.csv`
### Plots
- `results/phase9/plots/01_accuracy_comparison.svg`
- `results/phase9/plots/02_token_cost_comparison.svg`
- `results/phase9/plots/03_recovery_success_comparison.svg`
- `results/phase9/plots/04_discarded_token_ratio.svg`
- `results/phase9/plots/05_restart_vs_rollback.svg`
- `results/phase9/plots/06_ablation_pass_at_1.svg`
- `results/phase9/plots/07_ablation_discarded_ratio.svg`

## F. Limitations & Research Integrity Notes
- All metrics above are computed directly from raw JSON experiment records in `results/phase9/raw/`.
- Any method whose required Phase 8 checkpoint was missing is explicitly marked `NOT EVALUATED`.
- Mock-backend smoke runs test pipeline integrity only and must not be reported as `Qwen2.5-3B-Instruct` benchmark performance.
