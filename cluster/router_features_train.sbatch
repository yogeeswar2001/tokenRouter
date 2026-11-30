#!/bin/bash
#SBATCH --job-name=router-features-train
#SBATCH --partition=gtx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x-%j.out

set -eo pipefail
: "${SLURM_JOB_ID:?Submit this file with sbatch}"
. /etc/profile
module purge
module load llm-r580/2026.09
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"

export PYTHONPATH=src
export PYTHONPYCACHEPREFIX="$PWD/.venv/cache/pyc"
# Preserve the home used by hf auth login while keeping job caches in the venv.
export HF_HUB_CACHE="${HF_HUB_CACHE:-$PWD/.venv/cache/huggingface/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$PWD/.venv/cache/huggingface/xet}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

mode="${1:?Choose features, train, or train-array}"
shift
default_offline=0
if [[ "$mode" == features ]]; then
    default_offline=1
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-$default_offline}"
export TRANSFORMERS_OFFLINE="$HF_HUB_OFFLINE"

job="$SLURM_JOB_ID"
if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
    job="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
fi
work_dir="artifacts/cook_jobs/$job"

case "$mode" in
    features)
        command=(.venv/bin/python -u scripts/02_extract_features.py "$@")
        ;;
    train)
        command=(.venv/bin/python -u scripts/03_train.py "$@")
        ;;
    train-array)
        fold_count="${1:?Pass the number of folds including the full-pool reference}"
        shift
        task="${SLURM_ARRAY_TASK_ID:?Use sbatch --array for train-array}"
        variants=(semantic prefill_last prefill_multi)
        feature="${variants[$((task / fold_count))]:?Array index exceeds the feature variants}"
        command=(.venv/bin/python -u scripts/03_train.py "$@" --feature "$feature" --fold-index "$((task % fold_count))")
        ;;
    *)
        printf 'Unknown job mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac

# Cook delivers the warning to the batch shell. Forward it to the worker and
# wait for a successful checkpoint before requeuing this exact task.
worker=""
warning=""
wait_interrupted=0
forward() {
    wait_interrupted=1
    if [[ "$warning" != TERM ]]; then warning="$1"; fi
    if [[ -n "$worker" ]]; then kill "-$warning" "$worker" 2>/dev/null || true; fi
}
trap 'forward USR1' USR1
trap 'forward TERM' TERM INT

"${command[@]}" --override device=cuda --work-dir "$work_dir" &
worker=$!
if [[ -n "$warning" ]]; then kill "-$warning" "$worker" 2>/dev/null || true; fi
while true; do
    wait_interrupted=0
    if wait "$worker"; then result=0; else result=$?; fi
    if [[ "$wait_interrupted" == 0 ]]; then break; fi
done
if [[ "$result" == 75 && "$warning" == USR1 ]]; then
    printf 'Requeuing %s after a durable checkpoint\n' "$job"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
exit "$result"
