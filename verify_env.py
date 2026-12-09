"""Environment and System Diagnostic Tool for ReTrace-MAMR (Phase 1)."""

import sys
import os
import platform

print("=" * 65)
print(" ReTrace-MAMR: System & Environment Verification (Phase 1)")
print("=" * 65)

# 1. Python & OS
print(f"OS Platform:         {platform.system()} {platform.release()} ({platform.machine()})")
print(f"Python Executable:   {sys.executable}")
print(f"Python Version:      {sys.version.split()[0]}")
assert sys.version_info >= (3, 10), "Requires Python >= 3.10"
print("  -> Python environment: OK")

# 2. PyTorch & CUDA Check
print("-" * 65)
try:
    import torch
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU (Fallback)"
    print(f"PyTorch Version:     {torch.__version__}")
    print(f"CUDA Available:      {cuda_avail}")
    print(f"Compute Device:      {device_name}")
except ImportError:
    print("PyTorch:             Not installed in global environment.")
    print("                     (Using lightweight/deterministic mock & NumPy fallback)")

# 3. Core Dependencies
print("-" * 65)
for pkg in ["numpy", "transformers", "datasets", "yaml", "sympy"]:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"Library {pkg:12s}: {ver} [OK]")
    except ImportError:
        print(f"Library {pkg:12s}: Not installed (optional for offline testing)")

# 4. Project Package Import
print("-" * 65)
try:
    import retrace_mamr
    from retrace_mamr.agents import MetaThinkingAgent, ReasoningAgent, LLMClient
    from retrace_mamr.memory import CheckpointBuffer, CheckpointVerifier
    from retrace_mamr.recovery import HeuristicRecoveryController, LearnedRecoveryPolicy
    from retrace_mamr.eval import MathEvaluator, RecoveryMetricsTracker
    print("retrace_mamr:        All core modules successfully imported! [OK]")
except Exception as e:
    print(f"retrace_mamr:        Import error: {e}")

# 5. Directory Completeness
print("-" * 65)
base_dir = os.path.dirname(os.path.abspath(__file__))
req_dirs = ["retrace_mamr", "configs", "agents", "causal", "memory", "recovery", "train", "eval", "experiments", "data", "outputs", "tests", "frontend"]
missing = []
for d in req_dirs:
    p = os.path.join(base_dir, "retrace_mamr", d) if d not in ["data", "outputs", "tests", "frontend", "retrace_mamr"] else os.path.join(base_dir, d)
    if not os.path.exists(p):
        missing.append(d)

if not missing:
    print("Directory Structure: 100% Complete & Verified [OK]")
else:
    print(f"Missing directories: {missing}")

print("=" * 65)
print(" Ready for Step-by-Step Research Phase Execution!")
print("=" * 65)

