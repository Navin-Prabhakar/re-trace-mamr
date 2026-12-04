#!/bin/bash
#SBATCH --job-name=retrace_load_model
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
##SBATCH --account=<YOUR_ACCOUNT>   # Optional: default account is used if you have one

# ==============================================================================
# PARAM Rudra (IIT Patna) — Stage 2: Qwen2.5-3B-Instruct Loading & VRAM Test
# ==============================================================================

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs/slurm

# Use /scratch (200GB quota) for Hugging Face model cache instead of /home (50GB quota)
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

echo "======================================================================"
echo "Job ID        : $SLURM_JOB_ID"
echo "Node Allocated: $SLURM_NODELIST"
echo "HF_HOME       : $HF_HOME"
echo "Date & Time   : $(date)"
echo "======================================================================"

# 1. Load PARAM Rudra Miniconda module & activate environment
if command -v module &> /dev/null; then
    module purge
    module load MLDL/miniconda3 2>/dev/null || module load mldl/Miniconda 2>/dev/null || true
fi

if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate retrace_rudra
elif [ -d "$HOME/envs/retrace_rudra" ]; then
    source "$HOME/envs/retrace_rudra/bin/activate"
fi

# 2. Check for pre-downloaded offline model in /scratch
LOCAL_MODEL_DIR="/scratch/$USER/models/Qwen2.5-3B-Instruct"
EXTRA_ARGS=""
MODEL_ARG="Qwen/Qwen2.5-3B-Instruct"

if [ -d "$LOCAL_MODEL_DIR" ]; then
    echo "[*] Detected pre-downloaded offline model at $LOCAL_MODEL_DIR"
    MODEL_ARG="$LOCAL_MODEL_DIR"
    EXTRA_ARGS="--local_files_only"
fi

# 3. Benchmark Model Loading
python phase3.py \
    --mode test_load \
    --backend huggingface \
    --device cuda \
    --model_name "$MODEL_ARG" \
    --cache_dir "$HF_HOME" \
    $EXTRA_ARGS

echo "======================================================================"
echo "Model Loading Benchmark Finished."
echo "======================================================================"
