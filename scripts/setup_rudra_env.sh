#!/bin/bash
# ==============================================================================
# PARAM Rudra (IIT Patna) — Python Environment Setup Script
# Uses the official PARAM Rudra Miniconda module (mldl/Miniconda) to create
# an isolated environment with PyTorch, Transformers, and Datasets.
#
# Usage:
#   bash scripts/setup_rudra_env.sh
# ==============================================================================

set -e

ENV_NAME="retrace_rudra"
PYTHON_VERSION="3.11"

echo "======================================================================"
echo "    Setting up ReTrace-MAMR Environment on PARAM Rudra ($ENV_NAME)"
echo "======================================================================"

# 1. Load Official PARAM Rudra Modules (exact case from 'module avail')
if command -v module &> /dev/null; then
    echo "[*] Loading PARAM Rudra MLDL/miniconda3 module..."
    module purge
    module load MLDL/miniconda3 2>/dev/null || module load mldl/Miniconda 2>/dev/null || echo "[!] MLDL/miniconda3 not found, falling back to system conda/python."
fi

# Direct pip cache to /scratch to preserve /home quota (50GB limit)
if [ -d "/scratch/$USER" ]; then
    export PIP_CACHE_DIR="/scratch/$USER/.cache/pip"
    mkdir -p "$PIP_CACHE_DIR"
    echo "[*] Using /scratch pip cache: $PIP_CACHE_DIR"
fi

# 2. Setup isolated environment via Conda or Python venv
if command -v conda &> /dev/null; then
    echo "[*] Conda detected. Creating/activating conda environment: $ENV_NAME"
    CONDA_BASE=$(conda info --base)
    source "$CONDA_BASE/etc/profile.d/conda.sh"

    if conda info --envs | grep -q "$ENV_NAME"; then
        echo "[*] Environment '$ENV_NAME' already exists. Activating..."
        conda activate "$ENV_NAME"
    else
        echo "[*] Creating new conda environment with Python $PYTHON_VERSION..."
        conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"
        conda activate "$ENV_NAME"
    fi
else
    echo "[*] Conda not found. Setting up virtualenv at ~/envs/$ENV_NAME..."
    mkdir -p "$HOME/envs"
    python3 -m venv "$HOME/envs/$ENV_NAME"
    source "$HOME/envs/$ENV_NAME/bin/activate"
fi

# 3. Upgrade pip and install PyTorch + Transformers
echo "[*] Upgrading pip, setuptools, wheel..."
pip install --upgrade pip setuptools wheel

echo "[*] Installing HPC dependencies from requirements-hpc.txt..."
pip install -r requirements-hpc.txt

# 4. Verify installation
echo -e "\n[*] Verifying installed environment..."
python -c "
import sys, torch, transformers, datasets
print('Python:      ', sys.version.split()[0])
print('PyTorch:     ', torch.__version__)
print('CUDA Build:  ', torch.version.cuda)
print('Transformers:', transformers.__version__)
print('Datasets:    ', datasets.__version__)
"

echo -e "\n======================================================================"
echo " [SUCCESS] Environment '$ENV_NAME' is ready for Phase 3 on PARAM Rudra!"
echo " Note: CUDA availability will be True once inside a GPU SLURM job."
echo "======================================================================"
