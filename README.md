# ReTrace-MAMR: Selective Rollback and Verified Episodic Memory for Multi-Agent Reasoning

[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-81%20Passed-brightgreen)](file:///tests)
[![Base Paper](https://img.shields.io/badge/Base%20Paper-ICLR%202026-blue)](https://openreview.net)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue)](https://www.python.org/)

> **Research Core**: *Recover from contaminated reasoning without discarding every correct step that came before it.*

---

## 1. Project Overview

**ReTrace-MAMR** is a research framework for multi-agent LLM reasoning that extends **Dr. MAMR** (*"Unlocking the Power of Multi-Agent LLM for Reasoning: From Lazy Agents to Deliberation"*, ICLR 2026).

### The Research Gap Addressed
* **Dr. MAMR's Limitation**: Dr. MAMR addresses "lazy-agent collapse" by eliminating biased $1/T$ turn normalization, introducing Shapley-inspired causal credit assignment, and allowing the reasoning agent to issue `<restart>`. However, `<restart>` is an **all-or-nothing full restart**: it discards every preceding turn $\{y_1, \dots, y_{t-1}\}$, destroying sound intermediate derivations and incurring heavy recomputation and token waste.
* **The ReTrace-MAMR Solution**: Reasoning errors are frequently localized to a single faulty assumption or calculation. ReTrace-MAMR stores compact, **verified episodic checkpoints** in a bounded buffer ($|M_t| \le K$) and introduces a fine-grained recovery action space:
  $$\mathcal{A} = \{\text{CONTINUE}, \text{REVISE\_LAST}, \text{ROLLBACK\_1}, \text{ROLLBACK\_2}, \text{ROLLBACK\_3}, \text{FULL\_RESTART}, \text{FINISH}\}$$
  Guided by a lightweight recovery controller, the system rewinds only to the last sound checkpoint, pruning contaminated suffixes while preserving valid intermediate work.

---

## 2. Mathematical Formulations

### A. Base Step Advantage (Dr. MAMR)
$$A_{\text{step}} = \tilde{A}_{\text{outcome}} + \alpha \tilde{C}_{\text{causal}} + \beta \tilde{R}_{\text{restart}} \quad (\alpha = \beta = 0.1)$$

### B. Checkpoint Quality Score ($S_k$)
Evaluates the soundness of candidate checkpoint $k$ in buffer $B$:
$$S_k = w_c \cdot c_k + w_i \cdot C_k + w_v \cdot V_k - w_d \cdot D_k$$
* $c_k$: Reasoner confidence
* $C_k$: Shapley causal influence (via cosine threshold $0.9$ embedding grouping)
* $V_k$: Deterministic verification indicator ($\{0, 1\}$)
* $D_k$: Cross-agent disagreement metric

### C. Optimal Rollback Point Selection ($k^*$)
$$k^* = \arg\max_{k \in B} \left[ S_k - \lambda_{\text{age}} \cdot \text{age}(k) \right]$$
Balances checkpoint reliability against temporal distance.

### D. Recovery Utility ($R_{\text{rec}}$) & Controller Advantage
$$R_{\text{rec}} = \mathbb{I}[\text{final\_correct}] \cdot \mathbb{I}[\text{recovery\_used}] - \eta \cdot \frac{\text{discarded\_tokens}}{B_{\text{budget}}}$$
$$A_{\text{ctrl}} = A_{\text{outcome}} + \alpha \cdot C_{\text{causal}} + \beta \cdot R_{\text{rec}} - \lambda_t \cdot C_{\text{tokens}}$$
Directly penalizes wasted tokens, preventing unnecessary restarts.

---

## 3. Directory Structure

```text
retrace_mamr/
├── configs/
│   ├── rema_3b.yaml            # ReMA baseline (with 1/T normalization)
│   ├── mamr_3b.yaml            # Dr. MAMR baseline (turn debiased + full restart)
│   └── retrace_3b.yaml         # ReTrace-MAMR (selective rollback + buffer K=3)
├── agents/
│   ├── llm_client.py           # Multi-backend client (HF, OpenAI/vLLM, Mock)
│   ├── meta_thinker.py         # Meta-Thinking Agent (pi_h planner)
│   └── reasoner.py             # Reasoning Agent (pi_l solver with deliberation)
├── causal/
│   ├── embeddings.py           # Dense embeddings & cosine grouping (thresh=0.9)
│   └── influence.py            # Shapley causal drop & balance estimator
├── memory/
│   ├── checkpoint.py           # EpisodicCheckpoint dataclass
│   ├── verifier.py             # Deterministic math/bracket/contradiction verifier
│   ├── buffer.py               # Bounded buffer (|M_t| <= K) & scoring
│   └── replay.py               # Context reconstruction & suffix pruning
├── recovery/
│   ├── features.py             # State feature extraction (s_t)
│   ├── heuristic.py            # Calibrated rule-based controller (MVP)
│   ├── policy.py               # Lightweight learned recovery policy
│   └── rewards.py              # Verifiable restart & recovery utility
├── eval/
│   ├── math_eval.py            # LaTeX box extraction & equivalence verification
│   └── recovery_metrics.py     # Pass@1, discarded token ratio, recovery rate
├── train/
│   ├── collect_logs.py         # Trajectory logging & retrospective labeling
│   └── train_controller.py     # Offline supervised controller training
├── experiments/
│   ├── reproduce.py            # Controlled 3-seed benchmark comparison
│   └── ablation.py             # Ablation suite (K window, no verifier, etc.)
├── frontend/
│   ├── index.html              # Modern interactive research web dashboard
│   ├── app.js                  # Trajectory animator, KaTeX math renderer, Chart.js
│   ├── style.css               # Dark theme, checkpoint badges, animations
│   └── server.py               # Standalone standard library HTTP/REST server
├── tests/                      # 23 Unit tests for all components
├── data/                       # Evaluation benchmark samples & loaders
└── requirements.txt
```

---

## 4. Quickstart & Verification

### Running the Web Dashboard (Frontend)
To launch the interactive multi-agent deliberation studio in your web browser:
```powershell
python frontend/server.py --port 8080
```
Open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser to:
* Step through live multi-agent deliberation trajectories.
* Visually inspect episodic checkpoints, calculated scores ($S_k$), and pruned suffixes.
* Compare ReMA lazy-agent collapse vs. Dr. MAMR full restart vs. ReTrace selective rollback.
* Explore interactive benchmark metrics and ablation matrices.

### Running Unit Tests
All 50 deterministic unit tests execute in ~7 seconds without GPU requirements:
```powershell
python main.py test
```

### Phase 2: Dataset Loading & Answer Evaluation
To run dataset loading and evaluation benchmarks:
```powershell
# 1. Evaluate curated local JSONL dataset
python phase2.py --source jsonl --path data/sample.jsonl

# 2. Evaluate GSM8K benchmark
python phase2.py --source gsm8k --split test --limit 100

# 3. Evaluate MATH-500 benchmark subset
python phase2.py --source math500 --limit 10
```

### Phase 3: Qwen2.5-3B Integration on PARAM Rudra (IIT Patna)
For high-performance model inference and multi-agent experiments:
```powershell
# Local Windows Testing (Deterministic Mock Backend):
python phase3.py --mode test_env
python phase3.py --mode single --backend mock
python phase3.py --mode eval --num_questions 5 --backend mock

# PARAM Rudra (IIT Patna) A100 GPU Execution via SLURM:
sbatch slurm/01_test_gpu.sh             # Stage 1: Verify A100 GPU allocation
sbatch slurm/02_test_model_loading.sh   # Stage 2: Benchmark Qwen2.5-3B VRAM footprint
sbatch slurm/03_run_single_inference.sh # Stage 3: Single-problem 2-agent deliberation
sbatch slurm/04_run_eval_5.sh           # Stage 4: 5-question GSM8K evaluation
sbatch slurm/05_run_eval_20.sh          # Stage 5: 20-question GSM8K benchmark
```
*See [`docs/PARAM_RUDRA_GUIDE.md`](file:///c:/Users/Deepa/Downloads/MBA_BTP_PROJECT/docs/PARAM_RUDRA_GUIDE.md) for full supercomputing deployment details.*

### Running Benchmark Comparison
To evaluate ReMA vs. Dr. MAMR vs. ReTrace-MAMR:
```powershell
python -m retrace_mamr.experiments.reproduce --backend mock
```

### Running the Ablation Suite
To evaluate the 7 component ablations (verification, causal signals, window $K \in \{1, 3, 5\}$, token cost):
```powershell
python -m retrace_mamr.experiments.ablation
```

### Generating Trajectory Logs & Training the Policy
```powershell
python -c "
from retrace_mamr.train.collect_logs import TrajectoryCollector
from retrace_mamr.runner import DeliberationRunner
from retrace_mamr.agents import MetaThinkingAgent, ReasoningAgent, LLMClient
client = LLMClient(backend='mock')
runner = DeliberationRunner(MetaThinkingAgent(client), ReasoningAgent(client), mode='retrace')
collector = TrajectoryCollector(runner, log_dir='logs')
collector.collect_dataset_rollouts([{'problem': 'What is 10 + 20?', 'answer': '30'}])
"
```

---

## 5. Research Integrity Checklist

1. **No Untested Claims**: Expected result $\neq$ Reported result $\neq$ Actual measured result.
2. **Backbone Consistency**: All core comparisons are conducted on the identical base model (`Qwen2.5-3B-Instruct`).
3. **No Ground Truth Leakage**: Test-time recovery controllers have zero access to problem ground-truth labels.
4. **No Generic PRMs**: Strictly avoids unconstrained learned process reward models to avoid reward hacking collapse (as documented in Dr. MAMR Appendix G).

---

## 6. Phase 8: Learned Recovery Controller Training

- **Objective:** Train a lightweight PyTorch MLP recovery controller (`retrace_mamr/recovery/learned_controller.py`) on validated Phase 7 problem-grouped splits while keeping `Qwen2.5-3B-Instruct` frozen.
- **Model & Config:** Configurable via `configs/controller_training.yaml` (`hidden_dims: [32, 16]`, `ReLU`, `dropout: 0.2`, `AdamW`, balanced class weighting for imbalanced actions, early stopping on `val_macro_f1`).
- **Dataset & Preprocessing:** Loads `data/controller_dataset/splits/{train,validation,test}.jsonl` via `Phase7SplitDatasetLoader`, checks zero problem/trajectory overlap and zero feature leakage via `ControllerDatasetValidator`, excludes `AMBIGUOUS`/`UNLABELED` targets, and fits median imputation + missingness indicators + standardization strictly on `train` via `ControllerPreprocessor`.
- **Commands:**
  ```bash
  # Smoke test on synthetic multi-problem splits (CPU)
  python phase8.py --mode smoke_test

  # Train on validated Phase 7 splits
  python phase8.py --mode train --config configs/controller_training.yaml

  # Evaluate saved checkpoint on validation split
  python phase8.py --mode validate_val --checkpoint_dir checkpoints/controller
  ```
- **Checkpoint & Phase 6 Integration:** Saved to `checkpoints/controller/` (`model.pt`, `controller_metadata.json`, `training_history.json`, `validation_metrics.json`). Reload via `LearnedRecoveryController.load_checkpoint("checkpoints/controller")` and enforce Phase 5/6 eligibility & budget rules through `select_recovery_decision(state_features, state, executor)` with automatic safe `CONTINUE` fallback.
- **Known Limitation:** Full Phase 8 training requires non-empty `train` and `validation` splits from Phase 7; small Phase 6 runs (e.g., 3 questions) produce 0 validation examples and are rejected by `ControllerDatasetValidator` until more Phase 6 problems are collected.

---

## 7. Phase 9: Main Evaluation & Ablation Suite

- **Evaluation Pipeline:** `retrace_mamr/eval/main_evaluation.py`, `baseline_comparison.py`, `ablation_runner.py`, `recovery_metrics.py`, `efficiency_metrics.py`, `agent_behavior_metrics.py`, `statistical_analysis.py`, `result_validation.py`, and `report_generator.py`.
- **Configurations:** `configs/main_evaluation.yaml` and `configs/ablations.yaml`.
- **Commands:**
  ```bash
  # Check phase readiness
  python phase9.py --mode readiness

  # Run CPU mock smoke test (generates CSV tables, SVG plots, and report)
  python phase9.py --mode smoke_test

  # Submit full PARAM Rudra A100 GPU evaluation (7-hour allocation)
  sbatch slurm/10_phase9_main_eval.sh
  ```
- **Outputs:** Saved under `results/phase9/` (`raw/`, `tables/*.csv`, `plots/*.svg`, and `PHASE9_EVALUATION_REPORT.md`).

#   R e T r a c e - M A M R  
 