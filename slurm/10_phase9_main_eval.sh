#!/bin/bash
#SBATCH --job-name=retrace_p9_eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=07:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

# ==============================================================================
# PARAM Rudra (IIT Patna) — Phase 9: Main Evaluation & Ablations (A100 GPU)
# ==============================================================================

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs/slurm results/phase9

export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

echo "======================================================================"
echo "Job ID        : $SLURM_JOB_ID"
echo "Node Allocated: $SLURM_NODELIST"
echo "Date & Time   : $(date)"
echo "======================================================================"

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

DATASET="${DATASET:-gsm8k}"
NUM_QUESTIONS="${NUM_QUESTIONS:-25}"
OUTPUT_DIR="${OUTPUT_DIR:-results/phase9}"
OVERWRITE_FLAG="${OVERWRITE_FLAG:---overwrite}"

python phase9.py \
    --mode eval \
    --backend huggingface \
    --device cuda \
    --model_name "$MODEL_ARG" \
    --cache_dir "$HF_HOME" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --output_dir "$OUTPUT_DIR" \
    $OVERWRITE_FLAG \
    $EXTRA_ARGS

echo "======================================================================"
echo "Phase 9 Main Evaluation Finished."
echo "======================================================================"
