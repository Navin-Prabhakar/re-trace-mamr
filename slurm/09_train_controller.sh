#!/bin/bash
#SBATCH --job-name=retrace_p8_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

# ==============================================================================
# PARAM Rudra (IIT Patna) — Phase 7 Collection + Phase 8 GPU Controller Training
# ==============================================================================

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs/slurm data/controller_dataset checkpoints/controller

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
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Device count:', torch.cuda.device_count())"

python phase7.py --mode collect
python phase8.py --mode train --device cuda
python phase8.py --mode validate_val --device cuda

echo "======================================================================"
echo "Phase 8 GPU Controller Training Finished."
echo "======================================================================"
