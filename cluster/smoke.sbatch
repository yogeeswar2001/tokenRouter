#!/bin/bash
#SBATCH --job-name=cook-smoke
#SBATCH --partition=gtx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out

set -eo pipefail
: "${SLURM_JOB_ID:?Submit this file with sbatch}"
. /etc/profile
module purge
module load llm-r580/2026.09
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"

export PYTHONPATH=src
export PYTHONPYCACHEPREFIX="$PWD/.venv/cache/pyc"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLCONFIGDIR="$PWD/.venv/cache/matplotlib"
export HF_HOME="$PWD/.venv/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

srun .venv/bin/python -u scripts/00_smoke.py --override smoke.require_cuda=true
