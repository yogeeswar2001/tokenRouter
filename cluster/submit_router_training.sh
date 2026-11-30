#!/bin/bash
# Queue the full Part 2 workflow from the Cook login node.
set -euo pipefail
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
