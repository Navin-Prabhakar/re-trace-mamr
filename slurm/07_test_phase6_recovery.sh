#!/bin/bash
#SBATCH --job-name=retrace_p6_rec
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
##SBATCH --account=<YOUR_ACCOUNT>   # Optional: default account 'iitp' is used

# ==============================================================================
# PARAM Rudra (IIT Patna) — Phase 6: Heuristic Selective Recovery MVP Test
# Runs 3-question end-to-end recovery test with Qwen2.5-3B-Instruct on A100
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

python phase6.py \
    --mode eval \
    --baseline_mode heuristic \
    --backend huggingface \
    --device cuda \
    --model_name "$MODEL_ARG" \
    --cache_dir "$HF_HOME" \
    --dataset sample \
    --num_questions 3 \
    --k 3 \
    --max_turns 4 \
    --seed 42 \
    $EXTRA_ARGS

echo "======================================================================"
echo "Phase 6 Heuristic Recovery Integration Test Finished."
echo "======================================================================"
