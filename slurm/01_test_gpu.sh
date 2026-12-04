#!/bin/bash
#SBATCH --job-name=retrace_gpu_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
##SBATCH --account=<YOUR_ACCOUNT>   # Optional: default account is used if you have one

# ==============================================================================
# PARAM Rudra (IIT Patna) — Stage 1: A100 GPU & CUDA Verification
# Partition 'gpu': 8 nodes, 2x NVIDIA A100 (80GB HBM2e) per node
# ==============================================================================

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs/slurm

echo "======================================================================"
echo "Job ID        : $SLURM_JOB_ID"
echo "Node Allocated: $SLURM_NODELIST"
echo "Partition     : $SLURM_JOB_PARTITION"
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

# 2. Check NVIDIA SMI on GPU Node
echo -e "\n[NVIDIA-SMI OUTPUT]"
nvidia-smi

# 3. Run ReTrace-MAMR Hardware Diagnostic
echo -e "\n[RETRACE-MAMR GPU DIAGNOSTIC]"
python phase3.py --mode test_env

echo "======================================================================"
echo "GPU Test Completed Successfully."
echo "======================================================================"
