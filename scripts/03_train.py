"""Train a shared scorer and manage finished router bundle backups."""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from router.common.config import Config, load_config, plain_config, project_path, script_parser
from router.common.continuation import Stop, resume_run, run_with_signals
from router.common.runs import start_run, write_json, write_results, write_text
from router.data.schema import RouterDataset
from router.data.splits import Splits, load_splits, lomo_view
from router.eval.metrics import log_loss, probability_metrics, reliability_curve
from router.features.cache import FEATURE_NAMES, cache_root, definition, load_features, query_rows
from router.features.runtime import select_device
from router.models.bundle import load_bundle, save_bundle
from router.models.calibration import fit_temperature, probabilities
from router.models.hub import publish_bundle, restore_bundle
from router.train import TrainingRows, fit_shared, project_all

LOGGER = logging.getLogger(__name__)


def select_training_rows(
    dataset: RouterDataset, features: np.ndarray, cached_rows: np.ndarray,
    queries: np.ndarray, models: np.ndarray,
) -> TrainingRows:
    """Slice features and observed labels along both allowed axes."""
    query_idx = np.intersect1d(cached_rows, queries)
    axes = np.ix_(query_idx, models)
    return TrainingRows(features[np.searchsorted(cached_rows, query_idx)], dataset.Y[axes], dataset.mask[axes])


def fit_configuration(config: Config, settings: Config, *, epochs: int) -> Config:
    """Apply common tuning parameters to any encoder variant."""
    return {
        **config,
        "model": {**config["model"], "dimension": settings["dimension"], "dropout": settings["dropout"]},
        "optimizer": {
            **config["optimizer"], "lambda_u": settings["regularization"],
            "lambda_b": settings["regularization"], "epochs": epochs,
        },
    }


def tune(
    config: Config, feature_config: Config, dataset: RouterDataset, splits: Splits,
    rows: np.ndarray, device: torch.device, run: Path, write_config: Path | None,
    *, resume: bool = False, stop: Stop | None = None,
) -> None:
    """Choose one architecture for all variants from dev labels only."""
    models = np.asarray(splits.dev_models, dtype=np.int64)
    if not len(models):
        raise ValueError("Tuning requires designated dev models")
    grid = config["tuning"]
    qids = dataset.queries["qid"].iloc[rows].tolist()
    data = {}
    for name in FEATURE_NAMES:
        features, _ = load_features(cache_root(feature_config, False) / name, qids, definition(name, feature_config))
        data[name] = (
            select_training_rows(dataset, features, rows, splits.train_q, models),
            select_training_rows(dataset, features, rows, splits.val_q, models),
        )
    table_path = run / "grid.parquet"
    records: list[dict[str, Any]] = pd.read_parquet(table_path).to_dict("records") if table_path.exists() else []
    trials = itertools.product(grid["dimensions"], grid["regularization"], grid["dropout"], FEATURE_NAMES)
    for index, (dimension, regularization, dropout, name) in enumerate(trials):
        if stop is not None:
            stop.check()
        if index < len(records):
            continue
        settings = {"dimension": dimension, "regularization": regularization, "dropout": dropout}
        trial = fit_configuration(config, settings, epochs=grid["epochs"])
        LOGGER.info("Tuning %s on %d dev models with %s features", settings, len(models), name)
        train, val = data[name]
        checkpoint = run / f"trial-{index}.pt" if resume else None
        fit = fit_shared(train, val, trial, device, checkpoint=checkpoint, stop=stop)
        records.append({
            **settings, "feature": name, "best_epoch": fit.best_epoch, "val_log_loss": fit.best_val_loss,
        })
        write_results(table_path, pd.DataFrame(records))
        if checkpoint is not None:
            checkpoint.unlink(missing_ok=True)
            if stop is not None:
                stop.progress = True
    table = pd.DataFrame(records)
    columns = ["dimension", "regularization", "dropout"]
    average = table.groupby(columns)["val_log_loss"].mean()
    choice = average.idxmin()
    selected = dict(zip(columns, [int(choice[0]), float(choice[1]), float(choice[2])], strict=True))
    final_config = fit_configuration(config, selected, epochs=config["optimizer"]["epochs"])
    yaml_text = yaml.safe_dump(plain_config(final_config), sort_keys=False)
    write_text(run / "selected_train.yaml", yaml_text)
    if write_config is not None:
        base = load_config(write_config)
        updated = fit_configuration(base, selected, epochs=base["optimizer"]["epochs"])
        write_text(write_config, yaml.safe_dump(plain_config(updated), sort_keys=False))
    write_json(run / "summary.json", {
        "selected": selected, "mean_dev_val_log_loss": float(average.loc[choice]),
        "trials": len(records), "dev_models": dataset.models["model_id"].iloc[models].tolist(),
        "dev_val_log_loss_by_feature": table.groupby("feature")["val_log_loss"].min().to_dict(),
    })
    LOGGER.info("Selected %s using dev models. See %s", selected, run)


def train_one(
    config: Config, feature_config: Config, dataset: RouterDataset, splits: Splits,
    rows: np.ndarray, feature: str, held_out: int | None, smoke: bool, device: torch.device,
    run: Path,
    *, resume: bool = False, stop: Stop | None = None,
) -> None:
    """Train, calibrate and save a complete model bundle."""
    if held_out is None:
        model_idx = np.arange(splits.model_count)
        train_q, val_q = splits.train_q, splits.val_q
    else:
        view = lomo_view(splits, held_out)
        model_idx, train_q, val_q = view.shared_models, view.train_q, view.val_q
    qids = dataset.queries["qid"].iloc[rows].tolist()
    features, meta = load_features(
        cache_root(feature_config, smoke) / feature, qids, definition(feature, feature_config)
    )
    train = select_training_rows(dataset, features, rows, train_q, model_idx)
    val = select_training_rows(dataset, features, rows, val_q, model_idx)
    started = perf_counter()
    checkpoint = run / "training.pt" if resume else None
    result = fit_shared(train, val, config, device, checkpoint=checkpoint, stop=stop)
    truth, logits = val.y[val.mask], result.val_logits[val.mask]
    temperature = fit_temperature(logits, truth)
    raw, calibrated = probabilities(logits), probabilities(logits, temperature)
    observed = train.mask.sum(axis=0)
    per_model_rate = np.divide(
        np.where(train.mask, train.y, 0).sum(axis=0), observed,
        out=np.full(len(model_idx), 0.5), where=observed > 0,
    )
    constant = log_loss(truth, np.broadcast_to(per_model_rate, val.y.shape)[val.mask])
    # Each bundle carries the feature definition but not the training query IDs.
    bundle_feature = {key: meta[key] for key in ("definition", "config_hash", "details")}
    bundle_dir = run / "bundle"
    if resume and bundle_dir.exists():
        bundle = load_bundle(bundle_dir)
    else:
        bundle = save_bundle(
            bundle_dir, result.scorer, dataset.models["model_id"].iloc[model_idx].tolist(),
            bundle_feature, config, temperature,
        )
    z = project_all(result.scorer, features, config["optimizer"]["batch_size"])
    np.save(run / "z.npy", z, allow_pickle=False)
    write_json(run / "z_meta.json", {"qids": qids, "encoder_version": bundle.encoder_version, "shape": list(z.shape)})
    write_results(run / "training_curve.csv", pd.DataFrame(result.curve))
    write_json(run / "reliability.json", {
        "raw": reliability_curve(truth, raw), "calibrated": reliability_curve(truth, calibrated),
    })
    summary = {
        "smoke": smoke, "feature": feature, "device": str(device), "temperature": temperature,
        "held_out_model": None if held_out is None else dataset.models["model_id"].iloc[held_out],
        "model_ids": list(bundle.model_ids), "encoder_version": bundle.encoder_version,
        "train_queries": len(train.features), "validation_queries": len(val.features),
        "best_epoch": result.best_epoch, "epochs_run": len(result.curve),
        "val_raw": probability_metrics(truth, raw), "val_calibrated": probability_metrics(truth, calibrated),
        "val_constant_log_loss": constant, "beats_constant": log_loss(truth, raw) < constant,
    }
    write_json(run / "timing.json", {"wall_seconds": perf_counter() - started})
    write_json(run / "summary.json", summary)
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)
        if stop is not None:
            stop.progress = True
    LOGGER.info(
        "Saved %s. Validation log loss raw %.5f, calibrated %.5f, constant %.5f",
        run, log_loss(truth, raw), log_loss(truth, calibrated), constant,
    )


def completed_array_runs(array_ids: list[int]) -> list[Path]:
    """Find finished local training runs from the selected Slurm arrays."""
    jobs = project_path("artifacts/cook_jobs")
    runs: dict[Path, None] = {}
    for array_id in array_ids:
        completed = []
        for pointer in sorted(jobs.glob(f"{array_id}_*/run.json")):
            record = json.loads(pointer.read_text(encoding="utf-8"))
            run = Path(record["run"])
            if record["stage"].startswith("train_") and (run / "summary.json").is_file():
                completed.append(run)
        if not completed:
            raise ValueError(f"No completed training runs found for array {array_id} under {jobs}")
        runs.update(dict.fromkeys(completed))
    return list(runs)


def main(stop: Stop | None = None) -> int:
    """Select one training fold, tuning, publication or restore."""
    parser = script_parser(__doc__ or "", "configs/train.yaml")
    parser.add_argument("--feature", choices=FEATURE_NAMES, default="prefill_multi")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--held-out", help="Exact evaluation model ID from the saved splits.")
    group.add_argument("--fold-index", type=int, help="Zero for the full pool, 1 onward for evaluation folds.")
    group.add_argument("--tune", action="store_true")
    group.add_argument("--publish-only", type=Path)
    group.add_argument("--publish-array", nargs="+", type=int, metavar="JOB_ID",
                       help="Publish completed runs from one or more Slurm arrays.")
    group.add_argument("--restore-receipt", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--write-tuned-config", action="store_true")
    parser.add_argument("--publish-to", help="Private Hugging Face model repository ID.")
    parser.add_argument("--restore-to", type=Path)
    parser.add_argument("--work-dir", type=Path, help="Persist checkpoints across job allocations.")
    args = parser.parse_args()

    if args.restore_receipt:
        if not args.restore_to:
            parser.error("--restore-receipt needs --restore-to")
        restore_bundle(args.restore_receipt, args.restore_to)
        LOGGER.info("Restored bundle into %s", args.restore_to)
        return 0
    if args.write_tuned_config and not args.tune:
        parser.error("--write-tuned-config needs --tune")
    if args.smoke and args.tune:
        parser.error("--tune uses the full cache and dev models")
    if args.publish_to and (args.tune or args.smoke):
        parser.error("--publish-to is for finished full training bundles")

    config = load_config(args.config, args.override)
    repo_id = args.publish_to if args.publish_to is not None else config.get("hf_repo")
    if repo_id is not None and not isinstance(repo_id, str):
        parser.error("hf_repo must be a repository ID or null")
    repo_id = (repo_id or "").strip() or None
    if args.publish_only:
        if not repo_id:
            parser.error("--publish-only needs hf_repo in the config or --publish-to")
        LOGGER.info("Saved Hub receipt to %s", publish_bundle(args.publish_only, repo_id))
        return 0
    if args.publish_array:
        if not repo_id:
            parser.error("--publish-array needs hf_repo in the config or --publish-to")
        runs = completed_array_runs(args.publish_array)
        failures = 0
        for run in runs:
            if stop is not None:
                stop.check()
            try:
                LOGGER.info("Saved Hub receipt to %s", publish_bundle(run, repo_id))
            except Exception as error:
                failures += 1
                LOGGER.error("Hub upload failed (%s) for %s", type(error).__name__, run)
        LOGGER.info("Published %d/%d runs to %s", len(runs) - failures, len(runs), repo_id)
        return int(failures > 0)
    feature_config = load_config(project_path(config["paths"]["features_config"]))
    device = select_device(config["device"])
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    directory = project_path(feature_config["paths"]["processed"])
    dataset = RouterDataset.load(directory)
    splits = load_splits(directory / "splits.json", dataset)
    rows = query_rows(splits, len(dataset.queries), feature_config, args.smoke)
    resume = args.work_dir is not None

    def open_run(name: str, resolved: Config, features: tuple[str, ...]) -> Path:
        if not resume:
            return start_run(name, resolved)
        root = cache_root(feature_config, args.smoke)
        inputs = (directory / "meta.json", directory / "splits.json", *(root / key / "meta.json" for key in features))
        return resume_run(args.work_dir, name, resolved, inputs)

    if args.tune:
        run = open_run("tune", {**config, "feature_config": feature_config}, FEATURE_NAMES)
        if not (run / "summary.json").exists():
            tune(
                config, feature_config, dataset, splits, rows, device, run,
                args.config if args.write_tuned_config else None, resume=resume, stop=stop,
            )
        return 0
    if args.smoke:
        config = {**config, "optimizer": {**config["optimizer"], "epochs": config["smoke_epochs"]}}
    held_out = None
    if args.fold_index is not None:
        if not 0 <= args.fold_index <= len(splits.eval_models):
            parser.error(f"--fold-index must be in [0, {len(splits.eval_models)}]")
        if args.fold_index:
            held_out = splits.eval_models[args.fold_index - 1]
    if args.held_out:
        model_ids = dataset.models["model_id"].tolist()
        if args.held_out not in [model_ids[idx] for idx in splits.eval_models]:
            parser.error("--held-out must be an evaluation model in the dataset splits")
        held_out = model_ids.index(args.held_out)
    backup_repo = None if args.smoke else repo_id
    config = {**config, "hf_repo": backup_repo}
    run = open_run(f"train_{args.feature}", {
        **config, "feature_config": feature_config, "feature": args.feature, "held_out": held_out, "smoke": args.smoke,
    }, (args.feature,))
    if not (run / "summary.json").exists():
        train_one(
            config, feature_config, dataset, splits, rows, args.feature, held_out, args.smoke, device, run,
            resume=resume, stop=stop,
        )
    if stop is not None:
        stop.check()
    if backup_repo and not (run / "hub_backup.json").exists():
        try:
            LOGGER.info("Saved Hub receipt to %s", publish_bundle(run, backup_repo))
        except Exception as error:
            LOGGER.error(
                "Hub upload failed (%s). Local bundle saved at %s. Retry with --publish-only.",
                type(error).__name__, run,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_with_signals(main))
