# Phase 9 Evaluation Report: ReTrace-MAMR

## A. Experimental Setup
- **Dataset:** `math500` (25 problems)
- **Base Model:** `/scratch/navinp_iitp/models/Qwen2.5-3B-Instruct` (`backend=huggingface`)
- **Seeds:** `[42, 123, 456]`
- **Learned Controller Status:** `LOADED:checkpoints/controller`
- **Environment:** `{'python': '3.10.13', 'torch': '2.2.1', 'cuda_available': True, 'readiness': {'phase3_pipeline_ready': True, 'phase4_memory_ready': True, 'phase5_verifier_ready': True, 'phase6_recovery_ready': True, 'phase8_learned_controller_ready': True, 'learned_controller_dir': 'checkpoints/controller'}}`

## B. Main Baseline & Controller Results
| Method | Pass@1 (Mean ± Std) | Recovery Success | Avg Tokens | Discarded Ratio | Full Restarts | Rollbacks | Invalid Rollback Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rema` | 0.6 ± 0.1442 | 0.0 | 3812.7867 | 0.0 | 0.0 | 0.0 | 0.0 |
| `dr_mamr_restart` | 0.5733 ± 0.0231 | 0.0 | 1216.6667 | 0.0 | 0.0 | 0.0 | 0.0 |
| `continue_only` | 0.5467 ± 0.0833 | 0.0 | 1777.8667 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_revise` | 0.5867 ± 0.0231 | 0.5867 | 3077.1867 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_rollback_1` | 0.5867 ± 0.0611 | 0.8401 | 3834.9733 | 0.36 | 0.0 | 19.6667 | 0.0 |
| `full_restart` | 0.5733 ± 0.0611 | 0.5733 | 3119.28 | 0.8863 | 49.6667 | 0.0 | 0.0 |
| `heuristic` | 0.5867 ± 0.0231 | 0.4375 | 2949.36 | 0.1989 | 16.6667 | 2.0 | 0.0 |
| `learned_controller` | 0.5467 ± 0.0231 | 0.3333 | 3893.4667 | 0.0 | 0.0 | 0.0 | 0.0 |

## C. Ablation Results
| Ablation | Pass@1 (Mean ± Std) | Recovery Success | Discarded Ratio | Invalid Rollback Rate | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| `full_retrace_k3` | 0.5867 ± 0.0462 | 0.4579 | 0.2328 | 0.0 | 3011.6267 |
| `w_o_verification` | 0.5733 ± 0.0462 | 0.2262 | 0.0 | 0.0 | 1758.1867 |
| `w_o_causal_feature` | 0.6 ± 0.0693 | 0.4333 | 0.215 | 0.0 | 2996.5867 |
| `w_o_disagreement` | 0.56 ± 0.04 | 0.3897 | 0.1905 | 0.0 | 2738.5467 |
| `memory_k_1` | 0.4933 ± 0.0833 | 0.2652 | 0.2297 | 0.0 | 2812.8 |
| `memory_k_2` | 0.6133 ± 0.0924 | 0.4552 | 0.2265 | 0.0 | 3033.6 |
| `memory_k_5` | 0.5733 ± 0.0611 | 0.4389 | 0.2125 | 0.0 | 2967.9733 |
| `w_o_token_cost` | 0.52 ± 0.0 | 0.3621 | 0.2146 | 0.0 | 2968.5333 |
| `learned_controller_k3` | 0.5333 ± 0.0231 | 0.5556 | 0.0 | 0.0 | 3911.8533 |

## D. Statistical Analysis
```json
{'full_restart_vs_heuristic_seed0': {'n_pairs': 25, 'mean_diff_b_minus_a': 0.04, 't_statistic': 0.4399, 'discordant_a0_b1': 3, 'discordant_a1_b0': 2, 'mcnemar_chi2': 0.0}}
```

## E. Generated Artifacts
### Tables
- `results/phase9_math500/tables/main_baseline_comparison.csv`
- `results/phase9_math500/tables/ablation_comparison.csv`
### Plots
- `results/phase9_math500/plots/01_accuracy_comparison.svg`
- `results/phase9_math500/plots/02_token_cost_comparison.svg`
- `results/phase9_math500/plots/03_recovery_success_comparison.svg`
- `results/phase9_math500/plots/04_discarded_token_ratio.svg`
- `results/phase9_math500/plots/05_restart_vs_rollback.svg`
- `results/phase9_math500/plots/06_ablation_pass_at_1.svg`
- `results/phase9_math500/plots/07_ablation_discarded_ratio.svg`

## F. Limitations & Research Integrity Notes
- All metrics above are computed directly from raw JSON experiment records in `results/phase9/raw/`.
- Any method whose required Phase 8 checkpoint was missing is explicitly marked `NOT EVALUATED`.
- Mock-backend smoke runs test pipeline integrity only and must not be reported as `Qwen2.5-3B-Instruct` benchmark performance.
