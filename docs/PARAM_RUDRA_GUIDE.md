# ReTrace-MAMR: PARAM Rudra Supercomputing Guide (IIT Patna)

This guide provides exact, cluster-verified instructions for deploying and running **Phase 3 (Qwen2.5-3B-Instruct Integration)** on the **PARAM Rudra supercomputer at IIT Patna** (AlmaLinux 8.9, SLURM 23.11.10, NVIDIA A100 80GB HBM2e).

---

## 1. Official Cluster Specifications (PARAM Rudra, IIT Patna)

| Component | PARAM Rudra Specification | Local Development (Windows) |
| :--- | :--- | :--- |
| **Hostname** | `paramrudra.iitp.ac.in` | Localhost |
| **SSH / SFTP Port** | `4422` (external) / `22` (IITP internal) | N/A |
| **OS** | Linux — Alma 8.9 (`x86_64`) | Windows 11 |
| **Scheduler** | SLURM 23.11.10 | Direct Terminal |
| **GPU Nodes (`gpu`)** | 8 nodes, **2× NVIDIA A100 (80 GB HBM2e)** per node, 48 cores, 192 GB RAM | None / CPU Fallback |
| **Other Partitions** | `standard` (154 nodes, default), `cpu` (122 nodes), `hm` (32 nodes, 768 GB RAM) | N/A |
| **Storage Quotas** | `/home/$USER`: 50 GB soft / 60 GB hard<br>`/scratch/$USER`: **200 GB soft / 220 GB hard** (Lustre) | Local SSD |
| **Conda Module** | `module load mldl/Miniconda` | Global Python / venv |
| **Model & Precision** | `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`) | Deterministic Mock Engine |

> [!CAUTION]
> **Security & HPC Rules:**
> 1. **Never store passwords, 2FA codes, or QR secret keys** in source files, scripts, or logs. Change your temporary password on first login using `passwd`.
> 2. **Never run model inference on the login node.** Always submit GPU workloads via SLURM (`sbatch`).
> 3. **Use `/scratch/$USER` for model caches and active jobs**, and copy final results back to `/home/$USER` and your Windows laptop (`scratch` deletes files unaccessed for 3 months).

---

## 2. Connecting to PARAM Rudra (with CAPTCHA & 2FA)

### First-Time Login Setup
1. Open Windows PowerShell (or PuTTY / MobaXterm) and connect:
   - **Outside IITP campus (Port 4422):**
     ```powershell
     ssh <username>@paramrudra.iitp.ac.in -p 4422
     ```
   - **Inside IITP campus network (Port 22):**
     ```powershell
     ssh <username>@paramrudra.iitp.ac.in
     ```
2. **Solve the ASCII CAPTCHA** displayed in the terminal.
3. **Enter your cluster password.** (On your very first login, you will be prompted to change your temporary password).
4. **Set up Google Authenticator (2FA):**
   - A QR code and `otpauth://` secret will appear in the terminal.
   - Open **Google Authenticator** on your phone → tap **+** → **Scan a QR code**.
   - Enter the 6-digit verification code when prompted.

### Subsequent Logins
1. Run `ssh <username>@paramrudra.iitp.ac.in -p 4422`
2. Enter **CAPTCHA**
3. Enter **Verification Code** (6-digit code from Google Authenticator)
4. Enter **Password**

---

## 3. Transferring Your Project from Windows to PARAM Rudra

From **Windows PowerShell** (inside `C:\Users\Deepa\Downloads`):
```powershell
scp -r -P 4422 MBA_BTP_PROJECT <username>@paramrudra.iitp.ac.in:~/
```
*(Alternatively, use **WinSCP** with protocol **SFTP**, host `paramrudra.iitp.ac.in`, port **4422**.)*

> [!TIP]
> You will be prompted for the CAPTCHA, 6-digit Google Authenticator code, and password during `scp` / WinSCP connection.

---

## 4. Environment Setup on PARAM Rudra

Once logged into the PARAM Rudra login node:
```bash
cd ~/MBA_BTP_PROJECT
chmod +x scripts/*.sh slurm/*.sh
bash scripts/setup_rudra_env.sh
```
This automatically:
1. Loads `module load mldl/Miniconda`.
2. Creates the `retrace_rudra` Conda environment with Python 3.11.
3. Directs `pip` cache to `/scratch/$USER/.cache/pip` to protect your 50 GB `/home` quota.
4. Installs all dependencies from `requirements-hpc.txt`.

*(Optional)* Verify your cluster details anytime with:
```bash
./scripts/rudra_discovery.sh > rudra_info.txt
cat rudra_info.txt
```

---

## 5. Pre-Downloading Qwen2.5-3B-Instruct (Recommended)

Because compute nodes may not have direct outbound internet access, download the model weights once from the login node directly into `/scratch`:
```bash
module load mldl/Miniconda
conda activate retrace_rudra
python scripts/download_qwen_model.py --target_dir /scratch/$USER/models/Qwen2.5-3B-Instruct
```
All SLURM scripts in `slurm/` automatically check for `/scratch/$USER/models/Qwen2.5-3B-Instruct` and pass `--local_files_only` if present!

---

## 6. Submitting & Monitoring SLURM Jobs (`gpu` Partition)

All scripts in `slurm/` are pre-configured for PARAM Rudra's `gpu` partition (`#SBATCH --partition=gpu`, `#SBATCH --gres=gpu:1` for 1× NVIDIA A100 80GB):

### Stage 1: Verify A100 GPU Allocation & CUDA
```bash
sbatch slurm/01_test_gpu.sh
```
### Stage 2: Benchmark Model Loading & VRAM Footprint
```bash
sbatch slurm/02_test_model_loading.sh
```
### Stage 3: Single-Question 2-Agent Deliberation
```bash
sbatch slurm/03_run_single_inference.sh
```
### Stage 4: 5-Question Benchmark Evaluation
```bash
sbatch slurm/04_run_eval_5.sh
```
### Stage 5: 20-Question GSM8K Evaluation
```bash
sbatch slurm/05_run_eval_20.sh
```

### Monitoring Commands
| Action | Command |
| :--- | :--- |
| **Check Active Jobs** | `squeue --me` (or `squeue -u $USER`) |
| **Check Partition Status** | `sinfo` |
| **View Live Output** | `tail -f logs/slurm/<job_name>_<JOB_ID>.out` |
| **Check Job Details / Accounting** | `scontrol show job <JOB_ID>` / `sacct -j <JOB_ID>` |
| **Cancel a Job** | `scancel <JOB_ID>` |

---

## 7. Downloading Results Back to Windows

From **Windows PowerShell** (inside `C:\Users\Deepa\Downloads\MBA_BTP_PROJECT`):
```powershell
scp -r -P 4422 <username>@paramrudra.iitp.ac.in:~/MBA_BTP_PROJECT/results/phase3 ./results/
scp -r -P 4422 <username>@paramrudra.iitp.ac.in:~/MBA_BTP_PROJECT/logs/slurm ./logs/
```
