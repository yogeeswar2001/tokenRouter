#!/bin/bash
# Queue Part 2 and optionally its dependent Part 3 job from the Cook login node.
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --with-onboarding ) ]]; then
    printf 'Usage: %s [--with-onboarding]\n' "$0" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

features_job=$(sbatch --parsable cluster/router_features_train.sbatch features)
features_job="${features_job%%;*}"
tune_job=$(sbatch --parsable --dependency="afterok:$features_job" \
    cluster/router_features_train.sbatch train --tune --write-tuned-config)
tune_job="${tune_job%%;*}"
train_job=$(sbatch --parsable --dependency="afterok:$tune_job" \
    --array=0-47%4 cluster/router_features_train.sbatch train-array 16)
train_job="${train_job%%;*}"
printf 'Feature extraction: %s\nTuning: %s\nTraining array: %s\n' "$features_job" "$tune_job" "$train_job"

if [[ "${1:-}" == --with-onboarding ]]; then
    onboarding_job=$(sbatch --parsable --dependency="afterok:$train_job" --kill-on-invalid-dep=yes \
        cluster/router_onboarding.sbatch --arrays "$train_job")
    printf 'Onboarding: %s\n' "${onboarding_job%%;*}"
fi
