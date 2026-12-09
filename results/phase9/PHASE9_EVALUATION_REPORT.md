# Phase 9 Evaluation Report: ReTrace-MAMR

## A. Experimental Setup
- **Dataset:** `gsm8k` (25 problems)
- **Base Model:** `/scratch/navinp_iitp/models/Qwen2.5-3B-Instruct` (`backend=huggingface`)
- **Seeds:** `[42, 123, 456]`
- **Learned Controller Status:** `LOADED:checkpoints/controller`
- **Environment:** `{'python': '3.10.13', 'torch': '2.2.1', 'cuda_available': True, 'readiness': {'phase3_pipeline_ready': True, 'phase4_memory_ready': True, 'phase5_verifier_ready': True, 'phase6_recovery_ready': True, 'phase8_learned_controller_ready': True, 'learned_controller_dir': 'checkpoints/controller'}}`

## B. Main Baseline & Controller Results
| Method | Pass@1 (Mean ± Std) | Recovery Success | Avg Tokens | Discarded Ratio | Full Restarts | Rollbacks | Invalid Rollback Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rema` | 0.88 ± 0.04 | 0.0 | 1940.0933 | 0.0 | 0.0 | 0.0 | 0.0 |
| `dr_mamr_restart` | 0.8933 ± 0.0231 | 0.0 | 496.5333 | 0.0 | 0.0 | 0.0 | 0.0 |
| `continue_only` | 0.84 ± 0.0693 | 0.0 | 879.5467 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_revise` | 0.8533 ± 0.0231 | 0.8533 | 1488.6133 | 0.0 | 0.0 | 0.0 | 0.0 |
| `always_rollback_1` | 0.9333 ± 0.0462 | 0.9317 | 1978.68 | 0.9796 | 0.0 | 47.6667 | 0.0 |
| `full_restart` | 0.8933 ± 0.0611 | 0.8933 | 1474.8533 | 1.3003 | 50.0 | 0.0 | 0.0 |
| `heuristic` | 0.88 ± 0.04 | 0.5 | 783.8933 | 0.0103 | 0.0 | 1.0 | 0.0 |
| `learned_controller` | 0.8667 ± 0.0611 | 0.0 | 1947.9067 | 0.0 | 0.0 | 0.0 | 0.0 |

## C. Ablation Results
| Ablation | Pass@1 (Mean ± Std) | Recovery Success | Discarded Ratio | Invalid Rollback Rate | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| `full_retrace_k3` | 0.9067 ± 0.0462 | 0.8222 | 0.0292 | 0.0 | 966.36 |
| `w_o_verification` | 0.92 ± 0.0 | 0.3333 | 0.0102 | 0.0 | 845.5867 |
| `w_o_causal_feature` | 0.8667 ± 0.0231 | 1.0 | 0.0671 | 0.0 | 908.4133 |
| `w_o_disagreement` | 0.8933 ± 0.0611 | 0.6 | 0.018 | 0.0 | 869.32 |
| `memory_k_1` | 0.92 ± 0.04 | 0.9167 | 0.0262 | 0.0 | 895.92 |
| `memory_k_2` | 0.9067 ± 0.0462 | 0.6 | 0.0115 | 0.0 | 809.56 |
| `memory_k_5` | 0.9333 ± 0.0231 | 1.0 | 0.0128 | 0.0 | 869.2267 |
| `w_o_token_cost` | 0.9067 ± 0.0231 | 0.9167 | 0.0302 | 0.0 | 909.12 |
| `learned_controller_k3` | 0.8933 ± 0.0231 | 0.0 | 0.0 | 0.0 | 1886.9467 |

## D. Statistical Analysis
```json
{'full_restart_vs_heuristic_seed0': {'n_pairs': 25, 'mean_diff_b_minus_a': 0.0, 't_statistic': 0.0, 'discordant_a0_b1': 1, 'discordant_a1_b0': 1, 'mcnemar_chi2': 0.5}}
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
