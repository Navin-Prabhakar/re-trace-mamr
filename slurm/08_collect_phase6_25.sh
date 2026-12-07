#!/bin/bash
#SBATCH --job-name=retrace_p6_25q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

# ==============================================================================
# PARAM Rudra (IIT Patna) — Phase 6: Trajectory Collection
# ==============================================================================

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs/slurm results/phase6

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

LOCAL_MODEL_DIR="/scratch/$USER/models/Qwen2.5-3B-Instruct"
EXTRA_ARGS=""
MODEL_ARG="Qwen/Qwen2.5-3B-Instruct"

if [ -d "$LOCAL_MODEL_DIR" ]; then
    echo "[*] Detected pre-downloaded offline model at $LOCAL_MODEL_DIR"
    MODEL_ARG="$LOCAL_MODEL_DIR"
    EXTRA_ARGS="--local_files_only"
fi

DATASET="${DATASET:-gsm8k}"
NUM_QUESTIONS="${NUM_QUESTIONS:-100}"

python phase6.py \
    --mode eval \
    --baseline_mode heuristic \
    --backend huggingface \
    --device cuda \
    --model_name "$MODEL_ARG" \
    --cache_dir "$HF_HOME" \
    --dataset "$DATASET" \
    --num_questions "$NUM_QUESTIONS" \
    --k 3 \
    --max_turns 4 \
    --seed 42 \
    $EXTRA_ARGS

echo "======================================================================"
echo "Phase 6 25-Question Trajectory Collection Finished."
echo "======================================================================"
