#!/bin/bash
# ==============================================================================
# PARAM Rudra (IIT Patna) — Environment & Cluster Discovery Script
# Run this script on the login node or inside an interactive allocation to inspect
# cluster resources, SLURM partitions, storage paths, and available modules.
#
# Usage:
#   chmod +x scripts/rudra_discovery.sh
#   ./scripts/rudra_discovery.sh > rudra_info.txt
# ==============================================================================

echo "======================================================================"
echo "          PARAM Rudra (IIT Patna) Cluster Discovery Report"
echo "======================================================================"
echo "Date & Time       : $(date)"
echo "Hostname          : $(hostname)"
echo "Current User      : $(whoami)"
echo "Working Directory : $(pwd)"
echo "======================================================================"

echo -e "\n[1. OPERATING SYSTEM & KERNEL]"
uname -a
if [ -f /etc/os-release ]; then
    cat /etc/os-release | grep -E "PRETTY_NAME|VERSION"
fi

echo -e "\n[2. ENVIRONMENT MODULES AVAILABLE]"
if command -v module &> /dev/null; then
    echo "--- Loaded Modules ---"
    module list 2>&1
    echo "--- Available Python Modules ---"
    module avail python 2>&1
    echo "--- Available CUDA Modules ---"
    module avail cuda 2>&1
    echo "--- Available PyTorch Modules ---"
    module avail pytorch 2>&1
else
    echo "Environment-modules or Lmod not detected in current shell path."
fi

echo -e "\n[3. PYTHON & CONDA ENVIRONMENT]"
echo "Python Path    : $(which python 2>/dev/null || echo 'Not in PATH')"
echo "Python Version : $(python --version 2>&1 || echo 'N/A')"
echo "Python3 Path   : $(which python3 2>/dev/null || echo 'Not in PATH')"
echo "Python3 Version: $(python3 --version 2>&1 || echo 'N/A')"
echo "Conda Path     : $(which conda 2>/dev/null || echo 'Not in PATH')"
if command -v conda &> /dev/null; then
    echo "--- Conda Environments ---"
    conda env list
fi

echo -e "\n[4. SLURM SCHEDULER & PARTITIONS]"
if command -v sinfo &> /dev/null; then
    echo "--- Cluster Partitions (sinfo) ---"
    sinfo -o "%15P %10a %10l %12s %8c %10m %12G %10T %N"
    echo -e "\n--- User Allocations & Accounts ---"
    sacctmgr show user "$USER" withassoc format=User,Account,Partition,DefaultQOS 2>/dev/null || echo "sacctmgr command restricted"
    echo -e "\n--- Current User Jobs in Queue ---"
    squeue -u "$USER"
else
    echo "SLURM CLI (sinfo/squeue) not found on this node."
fi

echo -e "\n[5. STORAGE DIRECTORIES & QUOTAS]"
echo "HOME Directory     : $HOME"
echo "SCRATCH Directory  : ${SCRATCH:-'Not set as $SCRATCH'}"
echo "Current Disk Usage :"
df -h "$HOME" 2>/dev/null || df -h .

echo -e "\n[6. GPU STATUS (IF ON GPU NODE)]"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "nvidia-smi not available on this node (expected on login node)."
    echo "Run nvidia-smi inside an allocated GPU compute job."
fi

echo "======================================================================"
echo "Discovery complete. Inspect the output to configure your SLURM scripts."
echo "======================================================================"

