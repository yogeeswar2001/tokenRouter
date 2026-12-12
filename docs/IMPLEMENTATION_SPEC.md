# Adaptive, Continually-Learning LLM Router: Implementation Spec

Spec for a coding agent. It captures every decision made in the planning discussion. Read sections 0-4 fully before writing code, then implement the Parts in section 5 in order.

---

## 0. Rules for the coding agent

1. **Work in Part order** (section 5). After each Part, run its *Acceptance checks*. Do not start the next Part while checks fail.
2. **Never fabricate data or results.** Every number in any README, report or plot must come from a file the code produced under `artifacts/`. If something could not be run, say so in the report.
3. **Verify assumptions about the dataset before building on them** (section 4.3). Facts marked **[UNVERIFIED]** in this document were not confirmed by the planner. Inspect, then record findings in `docs/DATA_NOTES.md`.
4. **No leakage.** Anything used for training, tuning, calibration or anchor selection must never include the held-out model's test outcomes or the test queries. Add tests for this (Part 1).
5. **Reproducibility.** Every script takes a config path, sets all seeds, and writes `artifacts/runs/<run_id>/{config.yaml,git_hash.txt,results.*}`.
6. **Keep the code small and typed.** Type hints, docstrings, no hard-coded paths (use configs), pure functions where possible, `logging` rather than `print`, and `pytest` tests for all math.
7. **Control the encoder comparison.** For the main comparison, vary the input features and keep the scorer architecture, onboarding method, splits, evaluation queries and anchor indices fixed. Train separate scorer weights for each feature set. Compare active anchor selection separately at the same label budget.
8. **If blocked,** write the blocker and what you tried to `docs/BLOCKERS.md`, apply the documented fallback, and continue. Do not silently change the design.

---

## 1. Project in one page

**Problem.** Applications can choose among LLMs with different quality and cost. A fixed model wastes money on easy queries. A router with one prediction head per model must be retrained whenever a model is added.

**Idea.**
1. A small frozen LLM reads the prompt only (*prefill*, no generation). Pooled hidden activations pass through a trainable **projector** to a short vector `z(x) ∈ R^d` (d = 32), the query's "task demand".
2. Each training-pool model `m` has a learned vector `u_m ∈ R^d` and bias `b_m`. Predicted success is `p̂ = σ(z·u_m + b_m)`.
3. **Onboarding a new model** freezes the projector and shared scorer, and fits only `(u_new, b_new)` (d+1 = 33 numbers) from N labeled anchor queries. This is regularised logistic regression with a prior, plus a **Laplace posterior** that gives uncertainty.
4. A **routing policy** scores the eligible models for each incoming request and picks the cheapest one whose calibrated predicted success is at least τ. The trained parameters stay fixed while serving. Active learning happens during onboarding, when the router uses the labels collected so far to choose the next prompts to label.

**Testable hypothesis (not a guaranteed property).** At a fixed number of onboarding labels N, prefill-derived `z(x)` predicts an unseen model's success better than semantic-embedding and task-cluster baselines. A null result is acceptable: report it honestly and recommend the simpler design.

**Headline experiment.** Leave-one-model-out (LOMO) onboarding at N ∈ {10, 25, 50, 100, 200} with paired bootstrap confidence intervals, plus a quality-cost Pareto analysis of the router.

**Explicitly out of scope (do not build).** Hierarchical long-context probes, session pinning, continual learning from live traffic (see [future work](#12-future-work-routing-with-human-feedback)), Grafana dashboards, privacy handling beyond a simple `local_only` flag, multimodal/multi-turn inputs, and a real hosted-API integration.

**Prior work (cite in README).** EmbedLLM (learned model and query embeddings), RouterBench, LLMRouterBench, RouteLLM, FrugalGPT, GraphRouter. The scorer is essentially a bilinear / item-response-theory model. The contribution to be tested is *prefill-activation encoder + frozen-encoder onboarding + Bayesian onboarding with active anchors*. Do not claim novelty beyond that.

---

## 2. Fixed decisions and constraints

| Topic | Decision |
|---|---|
| Time budget | **3 days** of agent-assisted implementation |
| Compute | One GPU with **12 GB** memory. Not enough to serve 7B models in fp16 |
| Primary dataset | **LLMRouterBench** (HF `NPULH/LLMRouterBench`, file `bench-release.tar.gz`, about 1.28 GB, MIT licence), **lightweight pool** (about 20 open ~7B models) |
| Fallback dataset | **EmbedLLM** (HF `RZ412/EmbedLLM`: 112 models x 36,054 questions, correctness matrix, Apache-2.0), used only if the Step-0 checkpoint fails |
| Optional stretch | LLMRouterBench **flagship pool** (13 models, real dollar costs) for the cost-Pareto experiment only |
| Models run on the GPU | Only the **frozen backbone `Qwen/Qwen2.5-0.5B`** and the sentence embedder `sentence-transformers/all-mpnet-base-v2`. No benchmark model is downloaded or run |
| Cost | Real dollar cost **only** in the flagship pool. For the lightweight pool use a **proxy cost** = real token counts (if present) x a configurable per-model price tier (by parameter count). Label it "proxy" in every plot and table |
| Stack | Python 3.11, PyTorch, `transformers`, `sentence-transformers`, scikit-learn, scipy, pandas, pyarrow, matplotlib, pytest; FastAPI, uvicorn, httpx, prometheus-client; Locust; Docker (base `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`) |
| Upstream adapters | **Replay** (cached outcomes) and **mock** (latency / failure injection). A vLLM adapter is an optional stub |
| Observability | `/metrics` endpoint + Prometheus container + script-generated latency report. **No Grafana** |
| Experiment environment | Run GPU experiments on **Cook** using Slurm. Stage the Hugging Face weights and raw datasets before submitting jobs. Support `HF_HUB_OFFLINE=1` by reading weights and data from `.cache/hf/` and `data/raw/` |

**Cook setup.** Use the course-provided environment and keep all scripts runnable without Docker (`PYTHONPATH=src python scripts/...`). Confirm the module, Python environment and GPU request against the Cook guide before running jobs.

---

## 3. Repository layout

Create the scaffold in the current repository using the layout below. Include the configs, Dockerfile (targets `ml`, `gateway`, `loadtest`), Docker Compose and Makefile as their implementation parts require them.

```
configs/        data.yaml features.yaml train.yaml onboard.yaml policy.yaml registry.yaml
scripts/        00_smoke 00_inspect_data 01_prepare_data 02_extract_features 03_train
                04_run_lomo 05_routing_eval 06_make_report   (+ add: 07_bench_overhead 08_failure_injection)
src/router/
  common/       config.py  seed.py  runs.py          (ADD: config loader, seeding, run-dir/results writer)
  data/         schema.py dedupe.py splits.py loaders/{base,llmrouterbench,embedllm}.py
  features/     prefill.py semantic.py cache.py
  models/       projector.py scorer.py calibration.py cluster_baseline.py per_model_head.py
  train.py
  onboard/      map_fit.py laplace.py anchors.py
  eval/         metrics.py bootstrap.py lomo.py probe_difficulty.py routing_replay.py plots.py
  policy/       eligibility.py cost.py route.py
  gateway/      app.py registry.py resilience.py request_log.py metrics.py adapters/{base,replay,mock,vllm}.py
tests/  loadtest/  docs/  data/(raw,processed)  artifacts/(features,runs,reports)  .cache/hf
```

`gateway/logging.py` was renamed `request_log.py` to avoid shadowing the stdlib `logging` module.

---

## 4. Data contract

### 4.1 The canonical object

All downstream code consumes only this. No module other than a loader may touch raw files.

```python
@dataclass
class RouterDataset:
    queries: pd.DataFrame      # qid:str, text:str, family:str (source dataset), n_in_tokens:int|None
    models:  pd.DataFrame      # model_id:str, params_b:float|None, is_open:bool, tier:str
    Y:       np.ndarray        # [Nq, Nm] uint8 in {0,1}; undefined where mask == 0
    mask:    np.ndarray        # [Nq, Nm] bool; True = outcome observed
    tokens_in:  np.ndarray | None   # [Nq, Nm] float32
    tokens_out: np.ndarray | None   # [Nq, Nm] float32
    cost:    np.ndarray | None      # [Nq, Nm] float32, USD per call
    cost_kind: Literal["real", "proxy", "none"]
    meta:    dict              # source, pool, filters applied, versions, hashes
```

Persist to `data/processed/<name>/` (`queries.parquet`, `models.parquet`, `arrays.npz`, `meta.json`).

### 4.2 Primary source: LLMRouterBench

- Download: `hf download NPULH/LLMRouterBench bench-release.tar.gz --repo-type dataset --local-dir data/raw`, then `tar xzf data/raw/bench-release.tar.gz -C data/raw`.
- The dataset's `download.md` describes a `results/bench/<dataset>/...` layout and mentions "cloud storage" and a `bench.tar.gz` name, which does not match the archive on Hugging Face. **[UNVERIFIED]** Treat the extracted layout as unknown until inspected.
- Paper facts (the schema itself is **[UNVERIFIED]**):
  - Lightweight pool: about 20 models of ~7B, 15 datasets, 11,480 prompts, 229,600 instances.
  - Flagship pool: 13 models, 10 datasets, 12,446 prompts, 161,520 instances, real costs from OpenRouter / official APIs.
  - Per-instance records are described as containing prompt, output, input tokens, answer, cost and label.
  - Domains: math (e.g. AIME, LiveMathBench), code (HumanEval, LiveCodeBench), logic (BBH, KORBench), knowledge (MMLU-Pro, GPQA, HLE, SimpleQA) and others.
  - Some datasets are LLM-judged or agentic (ArenaHard, SWE-Bench, tau2-Bench).

### 4.3 Step-0 checkpoint (first 2-3 hours, blocks everything else)

Implement `scripts/00_inspect_data.py`. It must print and save to `docs/DATA_NOTES.md`:

1. Directory tree and file formats of the extracted archive.
2. One sample record per dataset (truncate long fields).
3. All model identifiers, and which datasets each model covers.
4. For every dataset: the set of label values, whether the label is binary, whether prompt text is present, and whether tokens and cost are present (per pool).
5. Number of prompts for which at least 15 models have an outcome.

**Decision rule.** Proceed with LLMRouterBench if all hold:
- (a) raw prompt text is recoverable per query;
- (b) at least 3 datasets have clean binary correctness labels (or labels that can be thresholded without ambiguity);
- (c) at least 12 models share at least 3,000 common prompts.

Otherwise **switch to the EmbedLLM loader**. Verify its files (`train.csv`, `val.csv`, `test.csv`, `question_order.csv`, `model_order.csv`) the same way, including whether the question text and source benchmark are present. If source family is missing, infer it with clustering and say so. Record the decision and reasons in `docs/DATA_NOTES.md`.

### 4.4 Filtering rules (loader responsibility)

- Keep only datasets with clean pass/fail correctness (math with verified answers, code with tests, logic, knowledge multiple-choice). **Exclude** LLM-judged, agentic and continuous-score datasets (ArenaHard, SWE-Bench, tau2-Bench, and any dataset whose labels are non-binary). Log every exclusion with its reason.
- Keep only prompts for which at least 15 models have an observed outcome, or the maximum available if fewer. Set `mask` accordingly. Never impute outcomes.
- **Deduplicate** near-identical queries (including multiple-choice prompts that differ only in option order) before splitting, so duplicates cannot straddle splits. Use normalised-text hashing plus MinHash or embedding cosine > 0.95, and log how many were removed.
- Do not add the held-out model's label information to anything outside its own onboarding set.

### 4.5 Cost handling

- `cost_kind="real"` if per-call dollar cost is present. Otherwise `cost_kind="proxy"`: `cost[i,m] = (tokens_in[i,m] * price_in[tier(m)] + tokens_out[i,m] * price_out[tier(m)]) / 1e6`, with tier prices in `configs/policy.yaml` (add a `price_tiers` block). If tokens are missing, use a flat per-call cost by tier.
- Define a prefill cost: `c_prefill = n_in_tokens * price_in[backbone_tier] / 1e6`, with the backbone tier price configurable (default 0.02 $/Mtok). Always include it in routed-system cost.
- Every table and figure involving cost must carry the label `cost: real` or `cost: proxy`.

### 4.6 Splits (two orthogonal axes)

**Query axis**
- Hold out **1-2 whole source families** as an OOD test set (never seen in training, validation or tuning).
- Split the remaining queries 70 / 10 / 20 (train / val / test), stratified by family.

**Model axis**
- Designate **3 "dev" models** as the simulated onboarding targets for hyperparameter tuning (d, regularisation, prior scale, K for clusters, calibration choices). Freeze those choices before the final LOMO experiment. Include the dev models among the shared models in each final fold.
- Evaluate onboarding by leave-one-model-out over up to **15 "eval" models**. Rotate each as held-out `F`; all of `F`'s outcomes are hidden from the shared training.
- For held-out `F`:
  - Shared components are trained on `train` queries x (all models except `F`); early stopping and calibration use `val` queries x (all models except `F`).
  - Anchors are sampled from `F`'s outcomes on `train + val` queries (the **anchor pool**).
  - `F` is tested on `test` queries and, separately, on the OOD families. Test queries are never used for anchors.
- If the pool has fewer than 18 models, reduce the number of eval models proportionally and keep 3 dev models if at least 10 models remain for eval.

Implement `splits.py` to return explicit index arrays, and `tests/test_splits.py` to assert disjointness of: train/val/test queries, OOD families vs. in-distribution families, anchor pool vs. test set, and that `F` has no entries in any shared-training index.

---

## 5. Parts (implement in order)

Parts are numbered 0-11. Priority tags: **P0** must finish, **P1** should finish, **P2** nice to have.

### Part 0 (P0): Environment, config, reproducibility

**Tasks**
- `common/config.py`: load YAML configs, allow `--override key=value`, return a frozen dataclass/dict.
- `common/seed.py`: `set_seed(seed)` for `random`, `numpy`, `torch` (CPU+CUDA), and deterministic flags where cheap.
- `common/runs.py`: create `artifacts/runs/<timestamp>_<name>/`, copy config, record git hash, write results as CSV/parquet and a `summary.json`.
- Confirm `make build && make smoke && make test` work (Docker) or `PYTHONPATH=src python scripts/00_smoke.py` (no Docker).

**Acceptance**
- `scripts/00_smoke.py` prints GPU name and memory, and imports every dependency.
- `pytest -q` passes; running any script twice with the same seed produces identical `summary.json`.

---

### Part 1 (P0): Data, outcome matrix, splits

**Tasks**
1. Implement `scripts/00_inspect_data.py` and run the Step-0 checkpoint (section 4.3). Write `docs/DATA_NOTES.md`.
2. Implement `loaders/base.py` (`class Loader: def load(self, cfg) -> RouterDataset`) and `loaders/llmrouterbench.py` (or `embedllm.py` on fallback), following sections 4.4-4.5.
3. `data/dedupe.py` and `data/splits.py` (section 4.6).
4. `scripts/01_prepare_data.py`: build `RouterDataset`, dedupe, split, save to `data/processed/`, print a summary table (queries per family, models, observed-cell fraction, cost kind).

**Interfaces**
```python
def make_splits(ds: RouterDataset, cfg, seed: int) -> Splits
# Splits: train_q, val_q, test_q, ood_q (np.ndarray of query indices),
#         dev_models, eval_models (lists of model indices)
def lomo_view(splits: Splits, held_out: int) -> LomoView
# LomoView: shared_models (all except held_out), anchor_pool_q (train+val), test_q, ood_q
```

**Acceptance**
- `tests/test_splits.py`: all disjointness assertions in section 4.6 pass.
- `tests/test_loader_contract.py`: `Y` is 0/1 wherever `mask` is True; no NaNs in observed cells; every `qid` is unique; `mask.sum(1) >= min_models` for every query.
- Summary table printed and saved in `artifacts/reports/data_summary.json`.

---

### Part 2 (P0): Feature extraction and caching

**Tasks**
1. `features/prefill.py`: run frozen `Qwen/Qwen2.5-0.5B` in **prefill only** (no generation, no labels). Capture the selected decoder layers with forward hooks and take the final state from the model's normalized output. Remove hooks even if the forward pass fails so batch retries release their tensors.
   - Layers `[8, 16, 24]` (config). The final layer features use the post-normalization state.
   - Two poolings per layer: **last real token** (respect `padding_side` and the attention mask) and **masked mean**.
   - Feature sets to emit:
     - `prefill_last`: last-token vector of the final layer, shape `[N, 896]` (hidden size **[UNVERIFIED]**: read it from the model config).
     - `prefill_multi`: concatenation of last-token and masked-mean at all configured layers.
   - Truncation: `max_length=2048`, keeping the first 512 and last 1,536 tokens when the prompt is longer. Store per-query `n_tokens` and `truncated` flags. Never truncate silently; report the truncation rate per family. See [long-prompt feature extraction](#13-future-work-long-prompt-feature-extraction) for full-prompt alternatives.
   - Process retained tokens in blocks of up to 256, carrying the attention KV cache across blocks and pooling over the entire retained sequence. This bounds temporary attention memory while preserving context across blocks.
   - Sort by length for batching, restore the original order, use fp16 on GPU. Batch size is configurable (default 8, auto-reduce on OOM).
   - Record median prefill latency per query (batch-size-1 timing on a sample of 200 queries), saved for Part 10.
2. `features/semantic.py`: `sentence-transformers/all-mpnet-base-v2` embeddings (768-d), same ordering.
3. `features/cache.py`: save feature sets as fp16 `.npy` under `artifacts/features/<set_name>/` with `meta.json` (backbone, layers, pooling, prompt-format version, config hash, qid order). Refuse to load a cache whose hash or qid order does not match the dataset.
4. `scripts/02_extract_features.py` to run all three.

**Acceptance**
- Shapes match `[Nq, D]`; no NaN/Inf; cache reload round-trips exactly.
- Unit test: padding does not change a query's features (batch of 1 vs. batch with padding agree within fp16 tolerance).
- Truncation rate and median prefill latency are written to `artifacts/reports/features.json`.
- Peak GPU memory stays under 12 GB (log it).

---

### Part 3 (P0): Shared scorer and training

**Model**
```python
class Projector(nn.Module):        # LayerNorm(in) -> Linear(in,256) -> GELU -> Dropout(0.1) -> Linear(256,d)
class SharedScorer(nn.Module):     # projector + U:[M,d] + b:[M]
    def z(self, feats): ...        # [B,d]
    def logits(self, z, model_idx): ...   # z @ U[model_idx].T + b[model_idx]  -> [B,|model_idx|]
```
Initialise `U ~ N(0, 0.1²)`, `b = 0`.

**Training** (`train.py`, `scripts/03_train.py`)
- Dense batching over queries: compute `Z = g(feats_batch)`, then logits for all training models `Z @ Uᵀ + b` -> `[B, M]`, with the loss computed only where `mask` is True (masked BCE).
- Loss: `mean_BCE_over_observed + λ_u * mean(‖u_m‖²) + λ_b * mean(b_m²)`.
- AdamW (lr 1e-3, weight decay 1e-4), up to 100 epochs, early stopping on **validation** log loss (patience 10), restore the best weights. Keep all feature tensors on the GPU if they fit (about 11k x 5.4k fp16 is small).
- Train once **per held-out model** (`shared_models` excludes `F`), per feature variant, per seed. Also train a reference "all models" router for the routing experiments.
- Save a `TrainedRouter` bundle: projector weights, `U`, `b`, model ids, `d`, feature-set name, `encoder_version` (hash of backbone + feature config + projector weights), training config.
- Add an opt-in Hugging Face backup to `scripts/03_train.py`. Save the complete bundle locally first, including its calibration and the exact backbone revision. Set `hf_repo` in `configs/train.yaml` to publish finished full-training bundles to a private model repository under the run ID. Record the repository, subfolder and full Hub commit hash in the run directory so the same bundle can be restored under `artifacts/`.
- Support retrying publication from an existing run directory. If Cook cannot reach the Hub, leave the bundle on disk and publish from a host with network access. Use the standard Hugging Face Hub credentials, including the saved `hf auth login` session, with write access to the destination.
- Cache `Z` for all queries (train, val, test, OOD) from the final projector.

**Hyperparameter tuning** uses **dev models and validation queries only**: grid over `d ∈ {16, 32, 64}`, `λ ∈ {1e-4, 1e-3, 1e-2}`, dropout, layer set (ablation: last layer only vs. multi-layer). Write the chosen values to `configs/train.yaml` and log the full grid.

**Acceptance**
- On a synthetic dataset (generated from the model's own assumptions with known `u`, `b`, `z`), training reaches a validation log loss within 5% of the Bayes optimum.
- On real data, validation log loss beats the best-constant-per-model predictor.
- Training curves are saved. Training one router takes minutes, not hours.

---

### Part 4 (P0): Calibration and metrics

**Tasks**
- `models/calibration.py`: temperature scaling `p = σ(logit / T)` fit by minimising log loss on **validation** (shared models only). Optional isotonic regression behind a flag. Report both pre- and post-calibration metrics.
- `eval/metrics.py`:
  - `log_loss` (clip `p` to `[1e-6, 1-1e-6]`), `brier`.
  - `ece` with 10 equal-mass bins, plus `reliability_curve(p, y)` data for plotting.
  - `auroc` (return NaN if one class only), `auprc`.
  - `pairwise_ranking_acc(p_F, p_others, y_F, y_others)`: over (query, other model) pairs where outcomes differ, the fraction in which the model that was actually correct got the higher predicted probability. Ties in prediction count 0.5. Exclude pairs with equal outcomes.
  - `slice_report(df, by=...)` for family, **hardness**, and in-distribution vs. OOD. Hardness is defined only from the *shared* (non-held-out) models' pass rate on the query: easy >= 0.8, hard <= 0.2, else medium.
- `eval/bootstrap.py`: `paired_bootstrap(metric_fn, preds_a, preds_b, y, B=1000, seed)` resampling queries, returning the mean difference and a 95% percentile CI. Add `model_level_bootstrap` that resamples held-out models.

**Acceptance**
- `tests/test_metrics.py`: log loss, Brier and AUROC match `scikit-learn` on random data; ECE = 0 for a perfectly calibrated synthetic predictor (large n); pairwise accuracy equals 1.0 for a perfect predictor and about 0.5 for random.
- Calibration reduces log loss (or leaves it unchanged) on validation for an artificially overconfident model.

---

### Part 5 (P0 for semantic, P1 for the rest): Baselines

All variants must plug into the *same* training, onboarding and evaluation code, so only the feature set (or the stated difference) changes.

| Variant | Definition | Onboarding for new model |
|---|---|---|
| `semantic` **(P0)** | `all-mpnet-base-v2` features -> same projector + scorer | Same MAP/Laplace onboarding |
| `prefill_last` **(P0)** | last-token, final-layer features -> same scorer | Same |
| `prefill_multi` **(P0)** | multi-layer, last+mean features -> same scorer | Same |
| `cluster` **(P1)** | KMeans on semantic embeddings fit on train queries (K from `{10,20,50}`, tuned on dev). Soft membership `Φ(x) = softmax(-‖x-c_k‖²/τ_c)`; per-model error `Ψ(m)_k = (e_k + α)/(n_k + α + β)`, α=β=1; quality `Q̂ = 1 - Φᵀ Ψ` | Estimate `Ψ(new)` from the N anchors with the same smoothing; report Beta intervals per cluster |
| `per_model_head` **(P1)** | New L2-regularised logistic regression on the *raw* prefill features for the new model only (no shared projector) | Fit on the N anchors, `C` tuned on dev |
| `no_prior` (ablation, P1) | `prefill_multi` onboarding with the prior switched off (very large prior scale) | Shows what the prior buys |
| `full_retrain` (reference, P1) | Retrain the entire shared model including the N anchors of `F` | Expensive upper reference; run for N ∈ {25, 100} only |
| Trivial baselines **(P0)** | `constant`: predict the anchor accuracy for every query; `prior_only`: N=0 (mean of training-model `(u,b)`) | n/a |
| `fixed_head_router` (routing only, P1) | One classification head per known model trained directly on prefill features (cannot onboard) | Used in Part 8 only |

**Acceptance**
- A single function `run_variant(variant, held_out, N, seed, strategy)` returns per-query predictions for `F`'s test queries for every variant above.
- The cluster baseline reproduces known behaviour on a synthetic dataset where error depends on within-cluster difficulty (it cannot capture it; the latent variants can).

---

### Part 6 (P0): New-model onboarding (MAP, Laplace, active anchors)

**Interfaces**
```python
def fit_map(Z: np.ndarray, y: np.ndarray, mu0: np.ndarray, prior_scale: float,
            prior_cov_inv: np.ndarray | None = None) -> np.ndarray:        # w* = [u; b], shape [d+1]
def laplace_posterior(Z, w_star, prior_cov_inv) -> np.ndarray:             # Sigma_post [d+1, d+1]
def predict(Zq, w_star, Sigma_post, kappa: float = 1.0) -> dict:           # mu, s2, p, p_lcb
def select_anchors(strategy, pool_idx, Z, n, seed, reveal_fn, **kw) -> np.ndarray
```
- `Z̃ = [Z, 1]`. `mu0` = mean of the shared models' `[u, b]`. Default prior: **isotropic** `N(mu0, prior_scale² I)`. An empirical covariance is optional and must be shrunk (`Σ0 = (1-α) diag(var) + α σ² I`), because with 13-20 training models it is badly estimated for d = 32.
- Solve with L-BFGS (`scipy.optimize.minimize`) or Newton iterations; the objective is convex.
- **Anchor strategies**
  - `random`.
  - `stratified`: equal allocation across source families, with the same query indices across encoder variants for each seed and budget.
  - `active`: start with `min(5, N)` random anchors, then in rounds of 5: refit, compute predictive variance `s²` for every unlabeled pool query, and choose the highest-`s²` queries with a greedy **k-center diversity** rule (skip candidates whose z-space distance to already-selected anchors is below a threshold). `reveal_fn(idx)` returns the held-out model's true outcomes for the chosen queries (simulated labeling) and must only be called for selected anchors.
- Onboarding never touches the projector, `U`, `b` of the shared models, or the shared calibration temperature.
- Calibration of the new model: report both raw Laplace-predictive probabilities and temperature-scaled ones (global `T`). Choose the default using **dev-model** calibration. If applying temperature scaling in routing, apply the same transform to both the predictive probability and conservative score, preserving `p_lcb <= p`.

**Acceptance (all on synthetic data, `tests/test_onboard.py`)**
- With `z ~ N(0,I_d)`, known `w_true`, `y ~ Bernoulli(σ(w·z))`: at N=200 the MAP estimate has cosine similarity > 0.9 with `w_true`.
- **Separable data does not diverge:** 10/10 correct anchors give a finite `w*` (the prior keeps it bounded).
- `trace(Σ_post)` decreases as N grows. As `s² -> 0` the predictive probability equals `σ(μ)`; as `s² -> ∞` it tends to 0.5.
- `p_lcb <= p` always for `kappa >= 0`.
- Active selection's posterior trace at N=25 is not worse than random's on average over 20 synthetic seeds (report the numbers; do not assert if it is not true on real data).

---

### Part 7 (P0): Principal experiment, LOMO onboarding, and the difficulty probe

**Tasks** (`eval/lomo.py`, `scripts/04_run_lomo.py`)
```
for variant in VARIANTS:                          # semantic, prefill_last, prefill_multi, cluster, per_model_head, ...
  for F in eval_models:                           # up to 15 held-out models
    train shared model on all models except F     # once per (variant, F, train_seed); cache the bundle
    for N in [10, 25, 50, 100, 200]:
      for strategy in [random, stratified, active]:
        for seed in 5 seeds:
          anchors = select(strategy, N, seed)    # shared for random/stratified, per variant for active
          onboard F; predict test + OOD queries
          record: log_loss, brier, ece, auroc, pairwise_rank_acc, plus slice metrics
```
- Write one long-format results table (`variant, F, N, strategy, seed, split, slice, metric, value`) to the run directory. The report step aggregates from it.
- For the main encoder comparison, use the same random or family-stratified anchors across variants for each held-out model, budget and seed. Evaluate active selection separately at the same label budgets. Start each active run from the same initial random anchors, then let each learned representation select subsequent anchors using its own posterior uncertainty and distances.
- **Compute note.** Onboarding is d+1 parameters, so it is cheap. The expensive part is training the shared model per `(variant, F)`; keep features on the GPU and reuse bundles. Use one training seed per `(variant, F)` initially and add seeds only if time remains.
- Aggregation and statistics: mean over `F` and seeds; **paired** bootstrap between each variant and the `semantic` baseline at each N (queries), plus model-level bootstrap over `F`. Report per-model results, not only averages.
- **Label efficiency:** smallest `N` at which a method's mean log loss is at most the `semantic` baseline's mean log loss at `N=100` (configurable). Also report the constant predictor and `prior_only` as floors.

**Difficulty probe** (`eval/probe_difficulty.py`)
- Within each family, label queries hard/easy from the **shared** models' pooled pass rate. Train a linear probe (logistic regression, cross-validated within family) on `z(x)` vs. on the semantic embedding, matching dimensionality (PCA the semantic embedding to d if needed). Report AUROC for both with CIs.
- Interpretation rule: "z is predictive of difficulty beyond topic" is claimed only if `z` beats the semantic probe with a CI excluding zero. Never describe features as mechanistic explanations.

**Acceptance**
- The pipeline runs end to end on a 3-model, 2-family subset in under 10 minutes (smoke mode, `--smoke` flag).
- The full run produces: onboarding curves (log loss vs. N per variant, with CI bands), a label-efficiency table, a calibration plot at N=50, and the probe result.
- If `prefill_*` do not beat `semantic`, the report says so plainly and recommends the simpler design.

---

### Part 8 (P1): Routing policy and offline replay

**Policy** (`policy/eligibility.py`, `policy/cost.py`, `policy/route.py`)
- Eligibility **first, as a hard filter** (a high neural score can never override it): context window fits the prompt, required tool/JSON support, privacy (`local_only` requests may only use `jurisdiction == local` models), availability. If none is eligible, return a clear error instead of picking an ineligible model.
- For each eligible model: calibrated `p̂_m(x)` (use `p_lcb` for newly onboarded models), expected direct cost from the per-model, per-family mean cost on **training** queries (never the realized test cost), plus `c_prefill`.
- Decision: choose `argmin_m c_m` subject to `p̂_m ≥ τ` (and a latency check when latency estimates are supplied). If the feasible set is empty: escalate to the strongest eligible model (default), or abstain if configured.
- Optional **cascade mode** (assumes a perfect verifier, state this in the report): expected cost adds `(1 - p̂_m) * C_fallback`; a wrong answer is escalated and its realized cost added.

**Replay evaluation** (`eval/routing_replay.py`, `scripts/05_routing_eval.py`)
- Use the held-out test queries and the full outcome matrix (offline benchmark mode). A router sees only features and its own parameters, never test outcomes.
- Sweep `τ` over ~50 values in `[0.5, 0.99]` to trace each router's (cost, accuracy) curve.
- Routers compared: strongest-only, cheapest-only, best-fixed (highest train accuracy), **cost-matched random mixture** (same model proportions as the learned router, random assignment), rule-based (prompt length + keyword heuristic), semantic router, cluster router, fixed-head prefill router, **proposed latent router**, and the **oracle** (plotted as an offline ceiling only, never as a comparator to claim parity with).
- Three pool settings: (1) all models trained; (2) held-out `F` onboarded with N=50 anchors; (3) pool without `F`. This shows whether onboarding adds value to routing.
- Metrics: accuracy, cost per request, **cost per successful task**, cost at matched quality (cheapest operating point reaching the best-fixed model's accuracy), and area under the normalised quality-cost curve. All include `c_prefill`. Label cost as real/proxy.
- Plot Pareto frontiers with bootstrap CIs over queries.

**Acceptance**
- Unit tests: eligibility filter always excludes models that violate context, tools, privacy or availability, regardless of `p̂`; the policy never returns an ineligible model.
- Sanity checks in the replay: strongest-only accuracy equals that model's test accuracy; the oracle is an upper bound on every router at every cost; the cost-matched random mixture is below the learned router if the router has learned anything.

---

### Part 9 (P1): Minimal gateway

**Endpoint.** `POST /v1/chat/completions` in OpenAI-compatible shape. Accept `messages`, `max_tokens`, and optional `metadata: {deadline_ms, privacy: "public"|"local_only", quality_target, query_id}`. Return an OpenAI-shaped completion plus response headers `x-router-model`, `x-router-p-hat`, `x-router-version`. Non-streaming is required; SSE streaming (mock adapter) is P2.

**Components**
- `registry.py`: load `configs/registry.yaml` (static metadata: id, exact version, adapter, context, tools, jurisdiction, prices) and the router bundle from `artifacts/`. **Version-skew guard:** each model's parameters carry the `encoder_version` they were fit under; refuse to start if it differs from the loaded encoder.
- Encoder in the gateway: load `Qwen/Qwen2.5-0.5B` (GPU if available, else CPU), run prefill in a thread pool so the event loop is not blocked. Micro-batching is P2.
- `adapters/`: `base.py` (`async def generate(request, deadline) -> Result`), `replay.py` (serves cached outputs keyed by `query_id`), `mock.py` (configurable latency distribution and failure rate for injection), `vllm.py` (optional stub).
- `resilience.py`: per-request deadline via `asyncio.wait_for`, up to 2 retries with jittered backoff and a retry budget, per-model **circuit breaker** (closed/open/half-open: open after 5 failures in a window, 30 s cooldown, one probe in half-open), and a fallback chain to the next-best eligible model. If the encoder fails or times out, route to a configured `default_model` (never fail the request because the router failed).
- `request_log.py`: one JSON line per request with: request id, model id + version, encoder version, `p̂`, decision, selection propensity (for exploration, if enabled), tokens, total and TTFT-equivalent latency, outcome if known, failure reason.
- `metrics.py` (already scaffolded): add histograms for encode / score / policy time separately.
- Mid-stream failures: no model switch after the first token has been sent; surface the error (document this).

**Acceptance**
- `uvicorn` starts, `/healthz` is OK, `/metrics` exposes the counters and histograms.
- Integration tests with the mock adapter: a `local_only` request never reaches a non-local model; with the primary model failing, the request succeeds via the fallback; the breaker opens after repeated failures and recovers after cooldown; an encoder failure falls back to `default_model`; a version mismatch refuses to start.
- A `curl` example for `/v1/chat/completions` is documented in the README.

---

### Part 10 (P2): Overhead measurement, load test, failure injection

**Tasks**
- `scripts/07_bench_overhead.py`: measure encode, score and policy latency at batch size 1 and a small batch, on GPU and CPU, and compare with the routed model's per-token cost. Write **break-even**: the prompt length below which prefill overhead exceeds the expected saving.
- `loadtest/locustfile.py`: replace the health check with `POST /v1/chat/completions` using prompts sampled from the test set and the mock adapter. Run at increasing users; record p50 / p95 / p99 latency, throughput (req/s), error rate and router overhead. Save to `artifacts/reports/systems.json`.
- `scripts/08_failure_injection.py`: mock failure rates of 0%, 10%, 30% and a slow-replica scenario; report success rate with and without fallback and breaker.
- Prometheus is scrape-only (`docker/prometheus.yml`); the latency report is script-generated (no Grafana).

**Acceptance**
- `make serve` and `make loadtest` run. `systems.json` exists with numeric p50 / p95 / p99, throughput and the **isolated router overhead in ms**.
- Failure-injection report shows measurable gains from fallback at 30% failure.

---

### Part 11 (P0): Documentation, report, resume packaging

**Tasks**
- `scripts/06_make_report.py`: read only from `artifacts/`, produce `docs/RESULTS.md` with all figures and tables, generated, not hand-written.
- `README.md`: problem, architecture diagram, how to run (Docker and no-Docker), dataset provenance and filters, results (or "not run"), limitations, prior-work credits.
- `docs/LIMITATIONS.md`: proxy cost, dataset scope (no structured extraction), few models, benchmark-only labels, unverified items resolved or not.
- Fill the resume bullets (section 10) **only with numbers that exist in `artifacts/`**.

---

## 6. Math reference

Notation: query `i`, model `m`, query features `f_i`, projector `g`, `z_i = g(f_i) ∈ R^d`.

**Scorer**
```
logit(i,m) = z_i · u_m + b_m              p̂(i,m) = σ(logit) = 1 / (1 + e^-logit)
```

**Training loss (observed cells Ω only)**
```
L = (1/|Ω|) Σ_{(i,m)∈Ω} BCE(y_im, p̂_im)  +  λ_u · mean_m ‖u_m‖²  +  λ_b · mean_m b_m²
BCE(y,p) = -[ y·log p + (1-y)·log(1-p) ]
```

**Temperature scaling (validation, shared models only)**
```
p_cal = σ(logit / T),   T = argmin_T LogLoss_val        (one parameter)
```

**Cluster baseline**
```
Φ(x)_k = softmax_k( -‖e(x) - c_k‖² / τ_c )               # e(x) = semantic embedding
Ψ(m)_k = (errors_k + α) / (n_k + α + β)                   # Beta smoothing, α=β=1
Q̂(x,m) = 1 - Φ(x)ᵀ Ψ(m)
```

**Onboarding (shared encoder frozen)**
```
z̃_j = [z_j ; 1]      w = [u ; b]      P(y_j = 1) = σ(w · z̃_j)       # logistic regression, d+1 parameters

MAP:      w* = argmin_w  Σ_j BCE(y_j, σ(w·z̃_j))  +  ½ (w-μ0)ᵀ Σ0⁻¹ (w-μ0)
          μ0 = mean of shared models' [u_m ; b_m],   Σ0 = prior_scale² · I   (default)

Laplace:  H = Σ_j p_j (1-p_j) z̃_j z̃_jᵀ  +  Σ0⁻¹           Σ_post = H⁻¹

Predict (new query, features z̃):
          μ  = w* · z̃                 s² = z̃ᵀ Σ_post z̃
          p  ≈ σ( μ / √(1 + π s² / 8) )            # averaged probability
          p_LCB = min(p, σ( μ - κ s ))              # conservative score for routing a new model
```
Behaviour to test: `s²=0 -> p=σ(μ)`; `s²→∞ -> p→0.5`; `p_LCB ≤ p`.

**Routing**
```
c_m = price_in·n_in + price_out·E[n_out | family, m] + c_prefill  (+ (1-p̂_m)·C_fallback in cascade mode)
choose  argmin_m c_m   s.t.  m eligible,  p̂_m ≥ τ,  latency feasible
```

**Metrics**
```
LogLoss = -(1/n) Σ [ y log p + (1-y) log(1-p) ]       Brier = (1/n) Σ (p-y)²
ECE     = Σ_bins (n_b/n) · | acc_b - conf_b |         (10 equal-mass bins)
Cost per successful task = total cost / number of correct answers
```

---

## 7. Evaluation protocol (summary)

| Question | Experiment | Primary outputs |
|---|---|---|
| Does `z` predict an unseen model's success better than baselines at fixed labels? | LOMO onboarding (Part 7) | Log loss / Brier vs. N per variant with CI; label-efficiency table; calibration plot; pairwise ranking accuracy |
| Does the prior and active selection help? | `no_prior` ablation; random vs. stratified vs. active | Paired differences with CI |
| Does `z` capture difficulty beyond topic? | Difficulty probe (Part 7) | Probe AUROC, `z` vs. semantic |
| Is the shared encoder reusable, or is retraining needed? | `full_retrain` reference; list models whose held-out residuals stay high | Gap to retraining; failure cases |
| Does routing improve the quality-cost trade-off, counting overhead? | Offline replay (Part 8) | Pareto curves, cost per successful task, cost at matched quality |
| What does serving cost? | Overhead, load test, failure injection (Part 10) | p50/p95/p99, throughput, router overhead ms, break-even prompt length |

**Statistical rules**
- Paired comparisons use identical evaluation queries and seeds. The main encoder comparison also uses identical anchor indices. In the active-selection experiment, pair results at the same label budget and initial anchor set while allowing later selections to differ.
- Report mean and 95% bootstrap CI over **queries** and over **held-out models**. With few models, state that model-level conclusions carry wide uncertainty and show per-model results.
- Tune using results from dev models on validation queries. In the final LOMO experiment, reveal the held-out model's labels for selected anchors during onboarding and use its test and OOD outcomes only for evaluation.
- The oracle is an offline ceiling. Never present parity with it as a result.
- The report states the conclusion that the data supports, including "no advantage over semantic embeddings" if that is what was found.

---

## 8. Edge cases checklist

| Area | Edge case | Required handling | Part |
|---|---|---|---|
| Labels | Noisy or weak verifiers (a wrong solution passes the tests, a correct answer rejected by format) | Note as label noise in limitations; do not clean labels by hand | 1, 11 |
| Labels | Missing outcomes correlated with difficulty | Check and report the missingness pattern per model; no imputation | 1 |
| Labels | Near-duplicate prompts across splits | Deduplicate before splitting; test | 1 |
| Labels | Benchmark contamination (backbone or models saw items) | State as a limitation | 11 |
| Features | Prompts longer than the backbone limit | Head+tail truncation, flagged, rate reported per family; never silent | 2 |
| Features | Padding / last-token errors | Mask-aware pooling; unit test | 2 |
| Features | Train/serve formatting mismatch shifts `z` | One shared prompt-format function with a version string, used by both training and the gateway | 2, 9 |
| Features | Backbone tokenizer differs from target models' tokenizers | Token counts for cost come from the data's recorded tokens, not the backbone's | 4.5 |
| Scorer | Model-ID memorisation (`u` large, `z` ignored) | Regularisation, dropout, tuning on dev models | 3 |
| Scorer | Overconfident logits | Temperature scaling; report reliability curves | 4 |
| Onboarding | Perfect separation (10/10 correct) | The prior keeps `w*` finite; test | 6 |
| Onboarding | Few failures among anchors (strong model) | Stratified/active selection; wider posterior is reported | 6 |
| Onboarding | Misspecified prior with few training models | Isotropic default; tune `prior_scale` on dev models | 6 |
| Onboarding | Laplace overconfidence at small N | Check calibration empirically; report raw and scaled | 6, 7 |
| Onboarding | New capability not in the learned space | Detect through persistently high held-out residuals on a slice; flag "representation mismatch" in the report | 7 |
| Onboarding | Version change of an upstream model | Treat as a new model (new id/version); the registry keys on exact version | 9 |
| Routing | No eligible model | Return a clear error | 8 |
| Routing | Threshold sensitivity, cost non-monotone in size (verbose models) | Sweep τ; expected output tokens modeled per model and family | 8 |
| Routing | Cheap-but-wrong costs more overall | Cascade mode includes `(1-p̂)·C_fallback`; report cost per successful task | 8 |
| Routing | Prefill overhead exceeds savings for short prompts | Measure break-even; document skip-routing option | 10 |
| Serving | Encoder failure / slow | Default-model fallback within the deadline | 9 |
| Serving | Upstream timeouts / mid-stream failure | Deadlines, retries, breaker, fallback before first token only | 9 |
| Serving | Version skew between encoder and stored model vectors | Refuse to start | 9 |
| Evaluation | Tuning on the held-out model or test set | Dev models and validation only; split tests | 1, 7 |
| Evaluation | Offline mode leaking oracle answers to the router | Router API takes features only; test | 8 |
| Evaluation | Ignoring overhead in comparisons | All router costs include `c_prefill` | 8 |

---

## 9. Schedule and priorities (3 days)

| When | Work | Exit criterion |
|---|---|---|
| **Day 1, first 3 h** | Part 0; Part 1 Step-0 checkpoint | `docs/DATA_NOTES.md` written; dataset decision made (LLMRouterBench or EmbedLLM) |
| Day 1 | Parts 1, 2, 3 | Cached features; a trained shared router on a smoke subset |
| **Day 2** | Parts 4, 5 (semantic + prefill variants first), 6, then 7 | Full LOMO table and onboarding curves for `semantic`, `prefill_last`, `prefill_multi` |
| **Day 3** | Part 8, Part 9 (minimal), Part 11; Part 10 and cluster / per-head baselines if time permits | `docs/RESULTS.md` and README generated from artifacts |

**Cut order if behind (first to drop is first listed):** flagship-pool experiment; SSE streaming and micro-batching; failure-injection script; Part 10 load test; `full_retrain` reference; `per_model_head` and `no_prior` ablations; the cluster baseline; the gateway beyond the mock adapter. **Never cut:** Step-0 verification, split-leakage tests, `semantic` vs. `prefill_*` LOMO experiment with CIs, calibration, onboarding tests.

**Compute plan (12 GB GPU).** Backbone prefill in fp16, batch size 8 with OOM auto-reduction. Features for about 10k queries live on the GPU. Training a shared router takes minutes; onboarding runs on CPU in milliseconds. Use `--smoke` flags (3 models, 2 families, N ∈ {10, 50}) for quick development before full runs.

---

## 10. Deliverables and definition of done

**Deliverables**
1. Working repo: `make build && make smoke && make test` pass; pipeline scripts `00`-`06` run end to end; gateway starts with `make serve`.
2. `docs/DATA_NOTES.md` (what was verified about the data), `docs/RESULTS.md` (generated), `docs/LIMITATIONS.md`, `README.md`.
3. `artifacts/reports/`: onboarding curves, label-efficiency table, calibration plots, difficulty-probe result, routing Pareto plots, systems report.

**Done when**
- All P0 acceptance checks pass and the LOMO experiment ran on at least 8 held-out models for the `semantic`, `prefill_last` and `prefill_multi` variants.
- The report gives an honest verdict on the hypothesis, with CIs, and a recommended design.
- Every number in the README can be traced to a file under `artifacts/`.

**Resume bullets** (fill brackets from real results only; delete any bullet whose experiment was not run)
- Built a reusable LLM router that predicts per-model success from small-LLM prefill activations and onboards unseen models by fitting only a 33-parameter vector with a Laplace posterior on N labeled queries.
- Evaluated with leave-one-model-out onboarding over [X] models and [Y] benchmarks; [result vs. semantic-embedding / cluster baselines at N = [..] with 95% CIs].
- Reduced [proxy] cost by [X]% at matched accuracy versus the best fixed model after counting prefill overhead; reported cost per successful task.
- Shipped an async FastAPI gateway with eligibility filtering, circuit breaker, retries and fallback, Prometheus metrics, and a Locust load test; measured router overhead of [X] ms and p95 latency of [Y] ms.

---

## 11. Assumptions and unverified items

| Item | Status |
|---|---|
| Extracted layout, field names and label types of `bench-release.tar.gz` | **Unverified.** Resolve in Step 0 |
| Whether prompt text is stored per instance | **Unverified.** Required by the decision rule |
| Whether the lightweight pool has dollar costs | Not expected (the paper reports GPU hours for that pool); proxy cost is the plan |
| EmbedLLM `question_order.csv` contains raw text and source benchmark | **Unverified** (fallback path) |
| Qwen2.5-0.5B hidden size and layer count (assumed 896 and 24) | Read from the model config at runtime |
| Cook module, Python environment and GPU request for this project | Confirm against the Cook guide. Run Slurm jobs with staged data and model weights |
| Docker images build cleanly | Verify the new scaffold's images in Part 0 |
| Prefill features outperform semantic embeddings | **A hypothesis, not an expectation.** Published routing work suggests embedding choice often matters little, so a null result is plausible |
| Structured extraction tasks | Not covered by the chosen data; out of scope |

If any **Unverified** item turns out wrong, record it in `docs/DATA_NOTES.md` or `docs/BLOCKERS.md`, apply the stated fallback, and continue.

---

## 12. Future work: Routing with human feedback

Use reinforcement learning from human feedback (RLHF) at the routing layer. The router's action is its choice of model, and the reward is whether the chosen response met the user's intent.

- **Collect feedback.** Let users mark each response as good or bad. Attach the rating to the specific response, request, model version and encoder version so a retry can receive its own rating.
- **Retry the current prompt.** After a bad rating, reroute the original prompt to a different eligible model with the highest predicted chance of satisfying the request, subject to the request's privacy, capability and budget constraints. If no alternative is eligible, tell the user.
- **Improve future routing.** Use the rated prompt's vector `z` and the binary rating to update the responding model's `u_m`. Start with regularized logistic updates in batches, using the current `u_m` as the prior and the frozen encoder to embed prompts. Use the updated vector when scoring later requests so feedback affects how the model ranks for similar prompts.
- **Evaluate the feedback loop.** Compare against the fixed router on positive rating rate, retry success and cost per request. Measure how often users submit ratings alongside those results.

---

## 13. Future work: Long-prompt feature extraction

Evaluate ways to let the router's prompt vector reflect information anywhere in a long prompt, including the middle and relationships between distant passages.

- **Full-context prefill.** Run one forward pass over the entire prompt when it fits the backbone's context window and the router's memory and latency budgets. Pool the resulting activations into one feature vector for the scorer.
- **Chunked prefill with aggregation.** For longer prompts, encode overlapping chunks that together cover the entire prompt. Give each chunk's pooled vector and original position to a small attention-based aggregator that learns to combine evidence across chunks into one prompt vector.
- **Evaluate what the router retains.** Compare both approaches with head-and-tail truncation on the same long prompts and model outcomes. Include prompts with decisive details in the middle and prompts that require combining details far apart. Compare prediction log loss, routing accuracy, prefill latency and peak GPU memory by prompt length.
