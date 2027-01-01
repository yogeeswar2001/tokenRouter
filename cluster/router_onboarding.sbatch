#!/bin/bash
#SBATCH --job-name=router-onboarding
#SBATCH --partition=k80
#SBATCH --nodes=1
#SBATCH --ntasks=1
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
export MPLCONFIGDIR="$PWD/.venv/cache/matplotlib"
# Small MAP fits are faster on one BLAS thread.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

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

# An explicit --work-dir can resume an earlier job's checkpoints.
.venv/bin/python -u scripts/04_run_lomo.py --work-dir "artifacts/cook_jobs/$SLURM_JOB_ID" "$@" &
worker=$!
if [[ -n "$warning" ]]; then kill "-$warning" "$worker" 2>/dev/null || true; fi
while true; do
    wait_interrupted=0
    if wait "$worker"; then result=0; else result=$?; fi
    if [[ "$wait_interrupted" == 0 ]]; then break; fi
done
if [[ "$result" == 75 && "$warning" == USR1 ]]; then
    printf 'Requeuing %s after a durable checkpoint\n' "$SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
exit "$result"
