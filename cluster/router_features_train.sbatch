#!/bin/bash
#SBATCH --job-name=router-features-train
#SBATCH --partition=gtx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -eo pipefail
: "${SLURM_JOB_ID:?Submit this file with sbatch}"
. /etc/profile
module purge
module load llm-r580/2026.09
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"

export PYTHONPATH=src
export PYTHONPYCACHEPREFIX="$PWD/.venv/cache/pyc"
export HF_HOME="$PWD/.venv/cache/huggingface"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

mode="${1:?Choose features, train, or train-array}"
shift
default_offline=0
if [[ "$mode" == features ]]; then
    default_offline=1
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-$default_offline}"
export TRANSFORMERS_OFFLINE="$HF_HUB_OFFLINE"

case "$mode" in
    features)
        srun .venv/bin/python -u scripts/02_extract_features.py "$@" --override device=cuda
        ;;
    train)
        srun .venv/bin/python -u scripts/03_train.py "$@" --override device=cuda
        ;;
    train-array)
        fold_count="${1:?Pass the number of folds including the full-pool reference}"
        shift
        task="${SLURM_ARRAY_TASK_ID:?Use sbatch --array for train-array}"
        variants=(semantic prefill_last prefill_multi)
        feature="${variants[$((task / fold_count))]:?Array index exceeds the feature variants}"
        srun .venv/bin/python -u scripts/03_train.py "$@" --override device=cuda \
            --feature "$feature" --fold-index "$((task % fold_count))"
        ;;
    *)
        printf 'Unknown job mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac
