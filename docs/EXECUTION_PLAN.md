# Token Router Execution Plan

Work through the five parts in order and run each part's acceptance checks before advancing. The [implementation spec](IMPLEMENTATION_SPEC.md) defines the interfaces, math, priorities and scope. Record blockers and attempted fixes in `docs/BLOCKERS.md` and use the spec's fallbacks where applicable.

## Part 1. Select and prepare the dataset

### What to implement

1. Create the repository scaffold needed for the data pipeline. Set up Python 3.11, YAML configs with CLI overrides, seeding, and run directories that capture the resolved config, Git revision and outputs. Add the dependency smoke check and support staged data and model weights for offline Slurm jobs on Cook.
2. Implement `scripts/00_inspect_data.py`. Inspect LLMRouterBench's lightweight pool for prompt text, label values and correctness criteria, model coverage, tokens and costs. Record the archive layout and a truncated sample per dataset.
3. Apply the dataset gate. Use LLMRouterBench if raw prompts are recoverable, at least three benchmark families have clean binary correctness labels or an unambiguous mapping to them, and the same group of at least 12 models shares at least 3,000 prompts. Otherwise inspect EmbedLLM's outcome splits and order files, verify text and model alignment, and document any inferred source families. Record the decision in `docs/DATA_NOTES.md`.
4. Implement the selected loader and `scripts/01_prepare_data.py`. Exclude unsuitable benchmark families and record why. Keep queries meeting the spec's model-coverage rule and store outcomes with an observation mask. Deduplicate near-identical prompts, including reordered multiple-choice options, before splitting. Save the canonical `RouterDataset` with provenance, available token data and configurable proxy costs for the lightweight pool.
5. Persist seeded query and model splits. Hold out one or two whole families for out-of-distribution (OOD) testing. Stratify the remaining queries by family into 70% train, 10% validation and 20% test. Designate the dev and evaluation models and expose explicit fold indices for shared training, anchors and evaluation.

### How to check

- Run the dependency smoke script. Confirm it reports the device and, on Cook, the GPU memory. Run data preparation twice with the same config and seed and compare split indices and result summaries.
- Review `docs/DATA_NOTES.md` for evidence for every dataset-gate criterion, the counts of prompts covered by at least 15 models, and the reason for the selected source. Check `artifacts/reports/data_summary.json` for query and model counts, exclusions, missingness and cost kind.
- Run `tests/test_loader_contract.py` and `tests/test_splits.py`. Verify unique query IDs, aligned arrays, binary observed labels, the configured coverage floor, and round-trip loading. Check that duplicate groups cannot cross splits, OOD families are isolated, anchor pools exclude both test sets, and each held-out model is excluded from its shared training and calibration indices.

## Part 2. Extract features and train the shared scorer

### What to implement

1. Implement `scripts/02_extract_features.py` and a versioned prompt formatter shared with the gateway. Extract `prefill_last` and `prefill_multi` from frozen Qwen2.5-0.5B hidden states using mask-aware last-token and mean pooling. Apply the spec's 2,048-token head-and-tail truncation, store flags and token counts, and use length-sorted fp16 batches on GPU with batch-size reduction on out-of-memory errors. Extract the `semantic` baseline with all-mpnet-base-v2.
2. Save feature arrays and metadata under `artifacts/features/` with ordered query IDs and configuration hashes. Read hidden dimensions from the model configuration and restore the original query order after batching.
3. Implement `scripts/03_train.py`. Train the shared projector and bilinear scorer with masked, regularized binary cross-entropy and validation early stopping. Use dev-model validation results to choose shared settings. Save a versioned bundle, training curves and projected query vectors for each encoder and held-out model. Also train an all-model reference for routing replay.
   Add opt-in backup of completed bundles to a private Hugging Face model repository. Record the exact repository path and commit for each run. Support publishing an existing bundle from another machine when Cook runs offline.
4. Fit temperature scaling on validation outcomes from each fold's shared models. Implement log loss, Brier score, ECE, AUROC, AUPRC, pairwise ranking accuracy, reliability curves and query- and model-level bootstrap utilities.

### How to check

- Verify that all three feature caches have one finite vector per query, reload exactly and reject mismatched query IDs or config hashes. Test a prompt alone and in a padded batch and compare its vector within fp16 tolerance.
- Confirm `artifacts/reports/features.json` contains truncation rates by family, batch-size-one prefill timing and peak GPU memory under the 12 GB budget.
- Verify that masked outcomes have no effect on training and that each fold bundle excludes its held-out model. Check that synthetic validation log loss comes within 5% of the Bayes optimum and compare real validation log loss with the best constant per model. The spec's training gate requires the learned scorer to beat that constant.
- Verify that a bundle restored from its recorded Hugging Face commit passes checksum validation and produces the same scores as the local copy. Simulate a failed upload and confirm the saved bundle can be published on retry without retraining.
- Run `tests/test_metrics.py` against reference metric values and edge cases. On synthetic overconfident predictions, verify that temperature scaling improves or preserves validation log loss. Confirm that the run records metrics before and after calibration.

### Run Part 2 on Cook

Use the Cook login node for file transfer, environment setup, model downloads, job submission, and status checks. Copy the updated `cluster/`, `configs/`, `scripts/`, `src/`, `tests/`, `Makefile`, `pyproject.toml` and `uv.lock` to Cook along with `data/processed/llmrouterbench_lightweight/`.

Use Cook's existing project `.venv`. On its login node, sync with prebuilt wheels and download the pinned public encoders directly from Hugging Face into `.cache/hf/`. The download command reuses cached files and only runs the downloader. All feature extraction, tuning, training, and calibration run in Slurm compute jobs.

```bash
cd ~/tokenRouter
UV_CACHE_DIR="$PWD/.venv/cache/uv" \
  .venv/bin/uv sync --locked --all-extras --no-install-project \
  --inexact --no-build --no-python-downloads --python .venv/bin/python
.venv/bin/hf version
HF_HOME="$PWD/.venv/cache/huggingface" HF_HUB_OFFLINE=0 make stage-models
```

For a Cook checkout without Hub access, copy the existing cache from the project root on your Mac.

```bash
rsync -avR -e 'ssh -l YOUR_NETID@umass.edu' ./.cache/hf/ cook.cs.umass.edu:~/tokenRouter/
```

Run the small extraction and training jobs first. Inspect the Slurm logs and `artifacts/reports/features_smoke.json` before queuing the full runs.

```bash
smoke_job=$(sbatch --parsable cluster/router_features_train.sbatch features --smoke)
sbatch --dependency="afterok:$smoke_job" cluster/router_features_train.sbatch train --smoke
```

To back up finished bundles automatically, set `hf_repo: OWNER/PRIVATE_REPO` in `configs/train.yaml` and check your existing Hugging Face CLI login on Cook. If needed, run `.venv/bin/hf auth login` with a token that can write to the private model repo. The training jobs use the same saved login as the CLI. Training saves the bundle locally first. With `hf_repo: null`, the run saves the bundle locally. Smoke runs and tuning also save their outputs locally.

```bash
.venv/bin/hf auth whoami
```

Full extraction and tuning run in sequence on one GPU each. Once both succeed, the training array runs up to four independent single-GPU tasks at a time. The prepared dataset has 15 evaluation folds plus the full-pool reference, giving 48 tasks across the three encoders.

```bash
bash cluster/submit_router_training.sh
```

Cook sends a warning roughly ten minutes before the two-hour limit. The batch script forwards it to the worker. Extraction checkpoints completed batches and timing samples, tuning checkpoints completed trials and epochs within a trial, and training checkpoints at epoch boundaries. After a successful checkpoint, the script requeues the same job or array task. Each task resumes from its own `artifacts/cook_jobs/<job-or-array-task-id>/` directory. Keep the checkout and input files consistent while the jobs are running. A cancellation or an allocation that made no checkpoint progress exits without requesting a continuation.

The training jobs allow Hub access by default. Use `HF_HUB_OFFLINE=1` when submitting an offline job. To retry a saved run's upload from your Mac, copy the run directory from Cook, check your local Hugging Face login, and run the command below. You can override the configured destination with `--publish-to OWNER/PRIVATE_REPO`.

```bash
.venv/bin/hf auth whoami
PYTHONPATH=src .venv/bin/python scripts/03_train.py --publish-only artifacts/runs/RUN_ID
```

Each upload also includes `metrics/summary.json`, `metrics/training_curve.csv`, `metrics/reliability.json`, and `metrics/timing.json` when those files are present. To backfill training reports for completed runs on Cook, pass the original and retry Slurm array IDs. The command reads the saved runs and uploads their files.

```bash
PYTHONPATH=src .venv/bin/python scripts/03_train.py --publish-array ORIGINAL_ARRAY_ID RETRY_ARRAY_ID
```

Keep the run's `hub_backup.json` receipt. Use it from your local checkout to restore the same bundle and verify its checksums.

```bash
PYTHONPATH=src .venv/bin/python scripts/03_train.py \
  --restore-receipt path/to/hub_backup.json --restore-to artifacts/bundles/RUN_ID
```

## Part 3. Onboard new models and run the principal experiment

### What to implement

1. Fit only the new model's vector `u` and bias `b` with MAP logistic regression, using a prior centered on the shared models. Compute its Laplace posterior, predictive probability and capped conservative routing score. Record raw and temperature-scaled predictions and use dev-model results to choose calibration and onboarding settings.
2. Implement random, family-stratified and active anchor selection. For the main encoder comparison, share random and stratified anchor IDs across variants. In the active-selection experiment, share the initial random anchors and let each variant pick later prompts using its own uncertainty and diversity scores. Reveal labels only for selected, observed anchors.
3. Implement `scripts/04_run_lomo.py` for the three core encoders, the constant and prior-only baselines, and any additional spec baselines within the time budget. Run the core comparison at 10, 25, 50, 100 and 200 labels across five anchor seeds. Reuse each fold's trained bundle across budgets, strategies and anchor seeds.
4. Save per-query predictions and long-format metrics by model, budget, strategy, seed, split and slice. Compute paired 95% intervals across queries and held-out models, onboarding curves, the label-efficiency table and the calibration plot at 50 labels. Run the within-family difficulty probe on `z` and dimension-matched semantic embeddings, with confidence intervals.

### How to check

- Run `tests/test_onboard.py`. Verify finite fits for all-correct anchors, cosine similarity above 0.9 for a known synthetic vector at 200 labels, the posterior variance and predictive probability limits, and `p_lcb <= p`. Compare active and random selection on posterior trace at 25 labels across 20 synthetic seeds.
- Instrument label access. Confirm each strategy stays within its label budget and reads only selected anchors. Check that fitting updates the new model's vector and bias with the shared projector, scorer and calibration frozen. Verify shared anchor IDs in the main comparison and shared initial anchor IDs in the active comparison.
- Run `scripts/04_run_lomo.py --smoke` on three models and two families and check the spec's ten-minute target. On Cook, complete the full run for at least eight held-out models across `semantic`, `prefill_last` and `prefill_multi`. Verify that the outputs contain separate in-distribution and OOD results, per-model metrics and the data needed to regenerate the figures and confidence intervals.

### Run Part 3 on Cook

From the project root, submit the smoke job and follow its log.

```bash
smoke_lomo=$(sbatch --parsable cluster/router_onboarding.sbatch --smoke)
tail -F "router-onboarding-${smoke_lomo}.out"
```

For a fresh run, submit Parts 2 and 3 together. The script captures the new training array ID from Slurm and passes it to Part 3. Part 3 starts after the entire training array succeeds.

```bash
bash cluster/submit_router_training.sh --with-onboarding
```

If the Part 2 runs are already saved, submit Part 3 directly. It finds the completed held-out bundles in `artifacts/runs` using their saved feature and held-out model IDs.

```bash
lomo_job=$(sbatch --parsable cluster/router_onboarding.sbatch)
tail -F "router-onboarding-${lomo_job%%;*}.out"
```

If several experiments produced bundles for the same held-out model and feature, select the experiment with `--training-runs` followed by the folder containing its Part 2 runs, or with `--arrays` followed by its original training array ID and any retry array IDs. Part 3 saves the selected bundle paths when the job starts so a requeue uses the same inputs.

The job uses four CPU cores in the `k80` partition and the existing project virtual environment. It loads local Part 2 feature files and saved fold bundles, and trains small dev-only projectors to select prior scale and calibration. The Cook login node only submits and monitors the job. A ten-minute Slurm warning triggers a requeue after durable progress. The job resumes saved dev training, experiment shards and report checkpoints from its run directory.

The log prints the run directory when training starts and when the experiment finishes. In that directory, start with `summary.json`, `onboarding_curves.png`, `label_efficiency.csv` and `calibration_50.png`. Use `per_model_metrics.csv` and `confidence_intervals.csv` for per-model and paired comparisons. The shard directories under `folds/` hold query predictions and selected anchors, including both raw and calibrated probabilities. The within-family difficulty probe runs on the first evaluation fold by default. Set `--override probe_folds=15` to run it across all 15 folds. The full run includes the constant and prior-only baselines and the optional no-prior ablation.

Full onboarding runs upload their reports, plots and `evaluation_shards.zip` under `onboarding/<run-id>/` in the private Hugging Face model repository configured by `hf_repo` in `configs/train.yaml`. The archive contains the per-query predictions, anchor selections and per-shard metrics. The job writes `hub_backup.json` locally once the upload succeeds. Set `hf_repo: null` to keep results local, or pass `--publish-to` to choose a private model repository for the current submission. Smoke runs save locally.

To publish a completed run or retry an upload, submit an upload-only job from the project root.

```bash
sbatch cluster/router_onboarding.sbatch --publish-only artifacts/runs/RUN_ID
```

## Part 4. Implement routing, offline replay and the gateway

### What to implement

1. Implement the per-request policy. Filter candidates by context, tool and JSON capabilities, privacy and availability. Choose the lowest-cost feasible model that clears the quality target and any latency constraint. Use train-derived cost estimates and the conservative score for newly onboarded models. Handle an empty feasible set with the specified fallback or abstention.
2. Implement `scripts/05_routing_eval.py`. Sweep the quality threshold and compare the learned policy with the spec's routing baselines and offline oracle. Run the all-model, 50-anchor onboarding and no-held-out-model pool settings. Measure accuracy, cost per request, cost per successful task, cost at matched quality and area under the normalized quality-cost curve. Include prefill cost and record Pareto frontiers with query-bootstrap intervals.
3. Build the FastAPI gateway with non-streaming OpenAI-compatible chat completions, a versioned model registry, mock and replay adapters, and CPU or GPU prefill outside the event loop. Add deadlines, bounded retries, circuit breakers and eligible fallback, including a default fallback for encoder failure. Expose `/healthz`, `/metrics`, routing headers and structured logs with outcomes when known.

### How to check

- Test that eligibility constraints hold even when an ineligible model has the highest score or is configured as the default. Verify threshold selection, latency handling, the strongest-eligible fallback and the error when every candidate is ineligible.
- In replay, verify that the policy selects a model before the evaluator reads realized test outcomes or costs. Record coverage for any missing outcomes. On the evaluated cohort, check that strongest-only matches that model's observed accuracy and that the oracle bounds the policies. Report the comparison with the cost-matched random mixture using the measured results.
- Launch `make serve` and call the chat endpoint, `/healthz` and `/metrics`. Use adapter integration tests to verify privacy filtering, primary failure and encoder failure fallback, breaker recovery, deadline enforcement and startup refusal for a mismatched encoder version. Inspect the response headers, JSON request log and encode, score and policy histograms.

## Part 5. Measure system performance and generate the report

### What to implement

1. Implement `scripts/06_make_report.py` to build `docs/RESULTS.md` and its figures and tables from saved artifacts. Include dataset provenance, the onboarding comparisons, the difficulty probe and the routing results. Apply the spec's priority and cut order for optional experiments and record skipped runs.
2. If the systems experiments fit the time budget, implement `scripts/07_bench_overhead.py`, the Locust chat workload and `scripts/08_failure_injection.py`. Measure encode, score and policy latency on CPU and GPU, compare prefill cost with expected savings, and test the gateway under increasing load and injected failures. Save latency percentiles, throughput, error rate, router overhead and any observed break-even point.
3. Finish the README, `docs/LIMITATIONS.md` and resume material. Include Docker and Cook instructions, a chat request example, dataset filters, prior work and the limitations of benchmark labels and proxy costs.

### How to check

- Run the report generator against the saved run artifacts. Open the generated report and verify all figures and tables resolve, every result traces to a run, and each cost figure and table labels the cost kind. Check that the conclusion reflects the observed differences and confidence intervals, including a null result if supported.
- For systems experiments that ran, verify `artifacts/reports/systems.json` has numeric p50, p95 and p99 latency, throughput, error rate and isolated router overhead. Verify that the failure report compares the same scenarios with and without fallback and the breaker.
- Run `make build`, `make smoke` and `make test`, plus the no-Docker smoke on Cook. Confirm that the README commands match the implemented entry points, the full onboarding run meets the eight-model minimum, and every reported number has a source artifact.
