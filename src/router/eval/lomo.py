"""Leave-one-model-out data access, dev tuning and held-out evaluation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from router.common.config import Config, project_path
from router.common.continuation import Stop
from router.common.runs import write_json, write_results
from router.data.schema import RouterDataset
from router.data.splits import Splits, lomo_view
from router.eval.metrics import log_loss, probability_metrics, query_hardness
from router.features.cache import FEATURE_NAMES
from router.models.bundle import TrainedRouter, load_bundle, save_bundle
from router.models.calibration import fit_temperature, probabilities
from router.models.onboard import fit_map, laplace_posterior, predict, prior_precision, select_anchors, temperature_scale
from router.train import TrainingRows, fit_shared, project_all

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fold:
    """Use observed outcomes only, and expose anchor outcomes through a guarded callback."""

    dataset: RouterDataset
    splits: Splits
    held_out: int
    training_models: np.ndarray | None = None

    @property
    def model_id(self) -> str:
        return self.dataset.models["model_id"].iloc[self.held_out]

    @property
    def shared_models(self) -> np.ndarray:
        if self.training_models is None:
            return lomo_view(self.splits, self.held_out).shared_models
        return self.training_models[self.training_models != self.held_out]

    def observed(self, rows: np.ndarray) -> np.ndarray:
        return rows[self.dataset.mask[rows, self.held_out]]

    def reveal(self, pool: np.ndarray):
        allowed = np.zeros(len(self.dataset.queries), dtype=bool)
        allowed[pool] = True

        def reveal(rows: np.ndarray) -> np.ndarray:
            if np.any(rows < 0) or np.any(rows >= len(allowed)) or not allowed[rows].all():
                raise ValueError("Anchor labels requested outside the observed pool")
            return self.dataset.Y[rows, self.held_out]

        return reveal


@dataclass(frozen=True)
class Projection:
    z: np.ndarray
    mu0: np.ndarray
    temperature: float
    shared_p: np.ndarray


def completed_bundle(run: Path) -> tuple[tuple[str, str], Path] | None:
    """Identify a completed full training fold by its saved summary."""
    summary = run / "summary.json"
    bundle = run / "bundle"
    if not summary.is_file() or not (bundle / "manifest.json").is_file():
        return None
    info = json.loads(summary.read_text(encoding="utf-8"))
    feature, model = info.get("feature"), info.get("held_out_model")
    if info.get("smoke") is False and feature in FEATURE_NAMES and model:
        return (feature, model), bundle.resolve()
    return None


def saved_bundles(root: Path, needed: set[tuple[str, str]]) -> dict[tuple[str, str], Path]:
    """Discover a unique completed bundle for each requested fold."""
    bundles = {}
    for summary in sorted(root.glob("*/summary.json")):
        entry = completed_bundle(summary.parent)
        if entry is None or entry[0] not in needed:
            continue
        key, path = entry
        if key in bundles and bundles[key] != path:
            raise ValueError(
                f"Multiple Part 2 bundles for {key} in {root}: {bundles[key]} and {path}. "
                "Select one experiment with --training-runs or --arrays."
            )
        bundles[key] = path
    return bundles


def array_bundles(array_ids: list[int]) -> dict[tuple[str, str], Path]:
    """Resolve completed local bundles from original and retry Slurm records."""
    bundles = {}
    jobs = project_path("artifacts/cook_jobs")
    for array_id in array_ids:
        pointers = sorted(jobs.glob(f"{array_id}_*/run.json"))
        if not pointers:
            raise ValueError(f"No task records found for array {array_id} in {jobs}")
        for pointer in pointers:
            record = json.loads(pointer.read_text(encoding="utf-8"))
            if record["stage"].startswith("train_") and (entry := completed_bundle(Path(record["run"]))) is not None:
                key, bundle = entry
                bundles[key] = bundle
    return bundles


def training_rows(fold: Fold, features: np.ndarray, rows: np.ndarray) -> TrainingRows:
    axes = np.ix_(rows, fold.shared_models)
    return TrainingRows(features[rows], fold.dataset.Y[axes], fold.dataset.mask[axes])


def prepare_bundle(
    directory: Path, fold: Fold, features: np.ndarray, metadata: Config, training: Config,
    device, stop: Stop,
) -> Path:
    """Train a dev or smoke fold with the Part 2 recipe and resumable epochs."""
    path = directory / "bundle"
    if (path / "manifest.json").is_file():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    train = training_rows(fold, features, fold.splits.train_q)
    val = training_rows(fold, features, fold.splits.val_q)
    checkpoint = directory / "training.pt"
    result = fit_shared(train, val, training, device, checkpoint=checkpoint, stop=stop)
    temperature = fit_temperature(result.val_logits[val.mask], val.y[val.mask])
    ids = fold.dataset.models["model_id"].iloc[fold.shared_models].tolist()
    save_bundle(path, result.scorer, ids, metadata, training, temperature)
    checkpoint.unlink(missing_ok=True)
    stop.progress = True
    return path


def project_fold(
    bundle: TrainedRouter, fold: Fold, features: np.ndarray, metadata: Config,
) -> Projection:
    """Verify model and feature identity before running the frozen projector."""
    expected = tuple(fold.dataset.models["model_id"].iloc[fold.shared_models])
    if bundle.model_ids != expected or bundle.metadata["feature"]["config_hash"] != metadata["config_hash"]:
        raise ValueError(f"Bundle feature or shared model mismatch for {fold.model_id}")
    z = project_all(bundle.scorer, features, 256)
    weights = bundle.scorer.U.detach().cpu().numpy()
    bias = bundle.scorer.b.detach().cpu().numpy()
    w = np.column_stack((weights, bias)).astype(np.float64)
    return Projection(z, w.mean(axis=0), bundle.temperature, probabilities(z @ weights.T + bias, bundle.temperature))


def fit_predict(
    z: np.ndarray, rows: np.ndarray, labels: np.ndarray, target: np.ndarray,
    mu0: np.ndarray, scale: float, kappa: float,
) -> dict[str, np.ndarray]:
    precision = prior_precision(len(mu0), scale)
    w = fit_map(z[rows], labels, mu0, scale, precision)
    covariance = laplace_posterior(z[rows], w, precision)
    return predict(z[target], w, covariance, kappa)


def tune_dev(
    run: Path, dataset: RouterDataset, splits: Splits, features: dict, training: Config,
    config: Config, device, stop: Stop,
) -> dict:
    """Choose prior scale and temperature use on dev models before meeting eval labels."""
    settings_path = run / "dev_settings.json"
    if settings_path.is_file():
        return json.loads(settings_path.read_text(encoding="utf-8"))
    # The three-model smoke test has only one dev model.
    # Full tuning uses dev-model labels exclusively, even for the dev projectors.
    dev_models = np.array(sorted(splits.dev_models)) if len(splits.dev_models) > 1 else None
    evaluations = []
    for variant in FEATURE_NAMES:
        values, meta = features[variant]
        for held_out in splits.dev_models:
            stop.check()
            fold = Fold(dataset, splits, held_out, dev_models)
            trial = run / "dev" / variant / str(held_out)
            scores_path = trial / "scores.json"
            if scores_path.is_file():
                evaluations.extend(json.loads(scores_path.read_text(encoding="utf-8")))
                continue
            bundle = prepare_bundle(trial, fold, values, meta, training, device, stop)
            projection = project_fold(load_bundle(bundle, device), fold, values, meta)
            pool, target = fold.observed(splits.train_q), fold.observed(splits.val_q)
            if not len(pool) or not len(target):
                raise ValueError(f"Dev model {fold.model_id} needs observed train and validation outcomes")
            reveal = fold.reveal(pool)
            records = []
            for seed in config["anchor_seeds"]:
                rows = select_anchors("random", pool, projection.z, min(config["dev_budget"], len(pool)), seed, reveal)
                y, truth = reveal(rows), dataset.Y[target, held_out]
                for scale in config["prior_scales"]:
                    p = fit_predict(projection.z, rows, y, target, projection.mu0, scale, config["kappa"])["p"]
                    for calibration, scores in (("raw", p), ("calibrated", temperature_scale(p, projection.temperature))):
                        records.append({
                            "variant": variant, "model": fold.model_id, "seed": seed, "prior_scale": scale,
                            "calibration": calibration, "log_loss": log_loss(truth, scores),
                        })
            write_json(scores_path, records)
            evaluations.extend(records)
            stop.progress = True
    table = pd.DataFrame(evaluations)
    write_results(run / "dev_scores.csv", table)
    means = table.groupby(["variant", "prior_scale", "calibration"])["log_loss"].mean().reset_index()
    chosen = means.sort_values(["log_loss", "prior_scale", "calibration"]).groupby("variant").head(1)
    settings = chosen.set_index("variant").to_dict("index")
    write_json(settings_path, settings)
    return settings


def ranking_by_query(p: np.ndarray, truth: np.ndarray, shared_p: np.ndarray,
                     shared_y: np.ndarray, shared_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count wins and comparable pairs for each query."""
    correct = truth[:, None] > shared_y
    valid = shared_mask & (truth[:, None] != shared_y)
    scores = np.where(p[:, None] == shared_p, 0.5, (p[:, None] > shared_p) == correct)
    return np.where(valid, scores, 0).sum(axis=1), valid.sum(axis=1)


def slice_metrics(frame: pd.DataFrame, key: dict) -> list[dict]:
    """Emit long-format metrics for each split, family and shared-model difficulty."""
    rows = []
    for split, split_frame in frame.groupby("split", sort=False):
        slices = [("all", split_frame)]
        for column in ("family", "difficulty"):
            slices.extend((f"{column}:{value}", group) for value, group in split_frame.groupby(column))
        for name, group in slices:
            values = probability_metrics(group["y"].to_numpy(), group["p"].to_numpy())
            pairs = int(group["rank_pairs"].sum())
            values["pairwise_rank_acc"] = float(group["rank_wins"].sum() / pairs) if pairs else None
            rows.extend({**key, "split": split, "slice": name, "metric": metric, "value": value,
                         "count": len(group)} for metric, value in values.items())
    return rows


def run_fold(
    path: Path, fold: Fold, variant: str, projection: Projection, settings: dict,
    config: Config, stop: Stop,
) -> None:
    """Write one resumable shard per anchor strategy and seed."""
    ds, held_out = fold.dataset, fold.held_out
    view = lomo_view(fold.splits, held_out)
    pool = fold.observed(view.anchor_pool_q)
    test, ood = map(fold.observed, (view.test_q, view.ood_q))
    if not len(pool) or not len(test) or not len(ood):
        raise ValueError(f"{fold.model_id} needs observed anchor, test and OOD outcomes")
    target = np.concatenate((test, ood))
    axes = np.ix_(target, view.shared_models)
    shared_y, shared_mask = ds.Y[axes], ds.mask[axes]
    truth = ds.Y[target, held_out]
    families = ds.queries["family"].to_numpy()
    base = pd.DataFrame({
        "qid": ds.queries["qid"].to_numpy()[target], "y": truth, "family": families[target],
        "split": ["test"] * len(test) + ["ood"] * len(ood), "difficulty": query_hardness(shared_y, shared_mask),
    })
    z, mu0, temperature = projection.z, projection.mu0, projection.temperature
    z_target = z[target]
    scale = settings["prior_scale"]
    kappa = config["kappa"]
    reveal = fold.reveal(pool)
    prior = predict(z_target, mu0, np.eye(len(mu0)) * scale**2, kappa)
    budgets = [n for n in config["anchor_budgets"] if n <= len(pool)]
    if not budgets:
        raise ValueError(f"No configured label budget fits {fold.model_id}'s pool of {len(pool)}")
    if len(budgets) < len(config["anchor_budgets"]):
        LOGGER.warning("%s has %d observed anchors; skipping budgets %s", fold.model_id, len(pool),
                       sorted(set(config["anchor_budgets"]) - set(budgets)))
    for strategy in config["strategies"]:
        for seed in config["anchor_seeds"]:
            stop.check()
            shard = path / f"{strategy}-{seed}"
            if (shard / "done.json").is_file():
                continue
            # Cache label reveals so active selection and all nested budgets share one labeling session.
            labels = {}

            def reveal_once(rows):
                new = [int(row) for row in rows if row not in labels]
                labels.update(zip(new, reveal(np.asarray(new, dtype=np.int64)), strict=True))
                return np.asarray([labels[row] for row in rows], dtype=np.uint8)

            order = select_anchors(
                strategy, pool, z, max(budgets), seed, reveal_once, families=families, mu0=mu0,
                prior_scale=scale, distance_fraction=config["active_distance_fraction"],
            )
            predictions, metrics, anchor_rows = [], [], []
            for n in budgets:
                stop.check()
                rows = order[:n]
                y = reveal_once(rows)
                results = {variant: fit_predict(z, rows, y, target, mu0, scale, kappa)}
                if variant == "semantic":
                    constant = np.full(len(target), y.mean())
                    results.update(constant={"p": constant, "p_lcb": constant}, prior_only=prior)
                if variant == "prefill_multi" and config["no_prior_ablation"]:
                    results["no_prior"] = fit_predict(z, rows, y, target, np.zeros_like(mu0), 100.0, kappa)
                anchor_rows.extend({
                    "variant": variant, "held_out": fold.model_id, "budget": n, "strategy": strategy, "seed": seed,
                    "position": i, "qid": ds.queries["qid"].iloc[row], "y": int(outcome),
                } for i, (row, outcome) in enumerate(zip(rows, y, strict=True)))
                for method, scores in results.items():
                    raw = scores["p"]
                    calibrated = raw if method == "constant" else temperature_scale(raw, temperature)
                    lcb = scores["p_lcb"]
                    lcb_cal = lcb if method == "constant" else temperature_scale(lcb, temperature)
                    key = {"variant": method, "held_out": fold.model_id, "budget": n, "strategy": strategy, "seed": seed}
                    primary = settings["calibration"] if method != "constant" else "raw"
                    chosen_p = calibrated if primary == "calibrated" else raw
                    chosen_lcb = lcb_cal if primary == "calibrated" else lcb
                    wins, pairs = ranking_by_query(chosen_p, truth, projection.shared_p[target], shared_y, shared_mask)
                    frame = base.assign(
                        **key, calibration=primary, labels_used=0 if method == "prior_only" else n,
                        p=chosen_p, p_raw=raw, p_calibrated=calibrated, p_lcb=chosen_lcb,
                        p_lcb_raw=lcb, p_lcb_calibrated=lcb_cal, s2=scores.get("s2", np.nan),
                        rank_wins=wins, rank_pairs=pairs,
                    )
                    metrics.extend(slice_metrics(frame, key))
                    predictions.append(frame)
            write_results(shard / "predictions.parquet", pd.concat(predictions, ignore_index=True))
            write_results(shard / "metrics.parquet", pd.DataFrame(metrics))
            write_results(shard / "anchors.parquet", pd.DataFrame(anchor_rows))
            write_json(shard / "done.json", {"budgets": budgets})
            stop.progress = True
