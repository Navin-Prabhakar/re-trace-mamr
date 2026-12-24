#!/bin/bash
#SBATCH --job-name=retrace_stage_d
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

# ==============================================================================
# PARAM Rudra (IIT Patna) — Stage D: Auditable Benchmark Evaluation (Sharded)
# ==============================================================================

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs/slurm results/stage_d

export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

if [ -f "/home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh" ]; then
    source "/home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh"
    conda activate retrace_rudra
elif command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate retrace_rudra
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

LOCAL_MODEL_DIR="/scratch/$USER/models/Qwen2.5-3B-Instruct"
EXTRA_ARGS=""
MODEL_ARG="Qwen/Qwen2.5-3B-Instruct"

if [ -d "$LOCAL_MODEL_DIR" ]; then
    echo "[*] Detected pre-downloaded offline model at $LOCAL_MODEL_DIR"
    MODEL_ARG="$LOCAL_MODEL_DIR"
    EXTRA_ARGS="--local_files_only"
fi

DATASET="${DATASET:-data/math500_test.jsonl}"
METHOD="${METHOD:-heuristic}"
SEED="${SEED:-42}"
START_IDX="${START_IDX:-0}"
END_IDX_ARG=""
if [ -n "${END_IDX:-}" ]; then
    END_IDX_ARG="--end_idx ${END_IDX}"
fi
CTRL_ARG=""
if [ -n "${CONTROLLER_DIR:-}" ]; then
    CTRL_ARG="--controller_dir ${CONTROLLER_DIR}"
fi
OUTPUT_DIR="${OUTPUT_DIR:-results/stage_d/${METHOD}_s${SEED}}"

python scripts/run_stage_d_eval.py \
    --backend huggingface \
    --device cuda \
    --model_name "$MODEL_ARG" \
    --cache_dir "$HF_HOME" \
    --dataset "$DATASET" \
    --method "$METHOD" \
    --seed "$SEED" \
    --start_idx "$START_IDX" \
    --output_dir "$OUTPUT_DIR" \
    $END_IDX_ARG \
    $CTRL_ARG \
    $EXTRA_ARGS
