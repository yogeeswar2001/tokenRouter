#!/usr/bin/env python3
"""Run dev tuning and the leave-one-model-out onboarding experiment."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from router.common.config import load_config, project_path, script_parser
from router.common.continuation import Stop, resume_run, run_with_signals
from router.common.runs import start_run, write_json, write_results
from router.data.schema import RouterDataset
from router.data.splits import Splits, load_splits, lomo_view
from router.eval.lomo import Fold, array_bundles, prepare_bundle, project_fold, run_fold, saved_bundles, tune_dev
from router.eval.lomo_report import build_report, difficulty_probe
from router.features.cache import FEATURE_NAMES, cache_root, load_features, query_rows
from router.features.runtime import select_device
from router.models.bundle import load_bundle
from router.models.hub import publish_onboarding

LOGGER = logging.getLogger(__name__)


def publish_results(run: Path, repo_id: str | None, stop: Stop) -> int:
    if not repo_id:
        return 0
    stop.check()
    receipt = run / "hub_backup.json"
    if receipt.is_file() and json.loads(receipt.read_text(encoding="utf-8"))["repo_id"] == repo_id:
        LOGGER.info("Onboarding results already backed up. Hub receipt: %s", receipt)
        return 0
    try:
        LOGGER.info("Saved Hub receipt to %s", publish_onboarding(run, repo_id))
    except Exception as error:
        LOGGER.error("Hub upload failed for %s. The reports are saved locally. Retry with --publish-only. %s", run, error)
        return 1
    return 0


def smoke_subset(dataset: RouterDataset, splits: Splits, rows: np.ndarray):
    """Select three models and exactly two query families for an end-to-end check."""
    models = [splits.dev_models[0], *splits.eval_models[:2]]
    if len(models) != 3:
        raise ValueError("The Part 3 smoke test requires three models")
    families = dataset.queries["family"].to_numpy()
    train, val, test, ood = [np.intersect1d(rows, group) for group in
                            (splits.train_q, splits.val_q, splits.test_q, splits.ood_q)]
    shared_families = set(families[train]) & set(families[val]) & set(families[test])
    if not shared_families or not len(ood):
        raise ValueError("A smoke cache must contain one common ID family and one OOD family. Use the full cache.")
    family = min(shared_families, key=lambda name: (-sum((families[rows] == name).sum() for rows in (train, val, test)), name))
    train, val, test = [group[families[group] == family][:24] for group in (train, val, test)]
    ood = ood[families[ood] == families[ood[0]]][:24]
    selected = np.sort(np.concatenate((train, val, test, ood)))
    axes = np.ix_(selected, models)
    subset = replace(
        dataset, queries=dataset.queries.iloc[selected].reset_index(drop=True),
        models=dataset.models.iloc[models].reset_index(drop=True),
        Y=dataset.Y[axes], mask=dataset.mask[axes],
        tokens_in=None, tokens_out=None, cost=None, cost_kind="none", meta={},
    )
    subset_splits = Splits(*(np.searchsorted(selected, group) for group in (train, val, test, ood)),
                           dev_models=[0], eval_models=[1, 2], model_count=3)
    return subset, subset_splits, np.searchsorted(rows, selected)


def main(stop: Stop) -> int:
    parser = script_parser(__doc__ or "", "configs/lomo.yaml")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--arrays", type=int, nargs="+", help="Select Part 2 by training array, including retries.")
    source.add_argument("--training-runs", type=Path,
                        help="Folder containing Part 2 run directories. Defaults to the configured Part 2 runs path.")
    source.add_argument("--smoke", action="store_true", help="Train and evaluate a three-model, two-family subset.")
    source.add_argument("--publish-only", type=Path, metavar="RUN_DIR",
                        help="Upload a completed onboarding run without repeating evaluation.")
    parser.add_argument("--publish-to", help="Private Hugging Face model repository ID.")
    parser.add_argument("--work-dir", type=Path, help="Persist work across Slurm allocations.")
    args = parser.parse_args()
    config = load_config(args.config, args.override)
    training = load_config(project_path(config["paths"]["train_config"]))
    repo_id = args.publish_to if args.publish_to is not None else training.get("hf_repo")
    if repo_id is not None and not isinstance(repo_id, str):
        parser.error("hf_repo must be a repository ID or null")
    repo_id = (repo_id or "").strip() or None
    if args.publish_only:
        if not repo_id:
            parser.error("--publish-only needs hf_repo in the training config or --publish-to")
        return publish_results(args.publish_only, repo_id, stop)
    if args.smoke:
        repo_id = None
    feature_cfg = load_config(project_path(config["paths"]["features_config"]))
    dataset_root = project_path(feature_cfg["paths"]["processed"])
    dataset = RouterDataset.load(dataset_root)
    splits = load_splits(dataset_root / "splits.json", dataset)
    if not splits.dev_models or not splits.eval_models:
        raise ValueError("The experiment requires nonempty dev and evaluation model sets")
    if not args.smoke and len(splits.dev_models) < 2:
        raise ValueError("Full onboarding tuning requires at least two designated dev models")
    device = select_device(config["device"])
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    use_smoke_cache = args.smoke and not (cache_root(feature_cfg, False) / "semantic/meta.json").is_file()
    feature_root = cache_root(feature_cfg, use_smoke_cache)
    rows = query_rows(splits, len(dataset.queries), feature_cfg, use_smoke_cache)
    qids = dataset.queries["qid"].iloc[rows].tolist()
    features = {}
    for variant in FEATURE_NAMES:
        directory = feature_root / variant
        definition = json.loads((directory / "meta.json").read_text(encoding="utf-8"))["definition"]
        if definition["name"] != variant:
            raise ValueError(f"Unexpected feature name in {directory}")
        features[variant] = load_features(directory, qids, definition)
    bundles = {}
    source_config = {}
    if args.smoke:
        dataset, splits, local_rows = smoke_subset(dataset, splits, rows)
        features = {variant: (values[local_rows], meta) for variant, (values, meta) in features.items()}
        config = {
            **config, "anchor_budgets": (1, 2), "anchor_seeds": config["anchor_seeds"][:1],
            "prior_scales": (0.5, 1.0), "dev_budget": 2, "reference_budget": 2, "calibration_budget": 2,
            "bootstrap_samples": min(config["bootstrap_samples"], 50),
        }
        training = {**training, "optimizer": {**training["optimizer"], "epochs": training["smoke_epochs"]}}
    else:
        needed = {(variant, dataset.models["model_id"].iloc[index])
                  for variant in FEATURE_NAMES for index in splits.eval_models}
        if args.arrays:
            bundles = array_bundles(args.arrays)
            location = f"arrays {args.arrays}"
        else:
            root = project_path(args.training_runs or training["paths"]["runs"]).resolve()
            source_config["training_runs"] = str(root)
            location = str(root)
            pointer = args.work_dir / "run.json" if args.work_dir else None
            if pointer is not None and pointer.is_file():
                saved_run = Path(json.loads(pointer.read_text(encoding="utf-8"))["run"])
                saved = load_config(saved_run / "config.yaml")
                if saved.get("training_runs") != str(root):
                    raise ValueError("The Part 2 run source changed since this Part 3 job started.")
                bundles = {tuple(key.split("/", 1)): Path(path) for key, path in saved["bundles"].items()}
            else:
                bundles = saved_bundles(root, needed)
        missing = needed - bundles.keys()
        if missing:
            raise ValueError(f"Missing completed Part 2 bundles in {location} for {sorted(missing)}.")
        bundles = {key: bundles[key] for key in sorted(needed)}
        # Use the exact activation dimension and regularization stored by Part 2 tuning.
        training = load_bundle(next(iter(bundles.values()))).metadata["training_config"]

    inputs = [dataset_root / "meta.json", dataset_root / "splits.json",
              *(feature_root / variant / "meta.json" for variant in FEATURE_NAMES)]
    inputs.extend(bundle / "manifest.json" for bundle in bundles.values())
    resolved = {
        **config, **source_config, "smoke": args.smoke, "training": training, "arrays": args.arrays or [],
        "bundles": {f"{variant}/{model}": str(path) for (variant, model), path in bundles.items()},
    }
    run = (resume_run(args.work_dir, "lomo", resolved, inputs) if args.work_dir else
           start_run("lomo", resolved))
    LOGGER.info("Part 3 run directory: %s", run)
    if (run / "summary.json").is_file():
        return publish_results(run, repo_id, stop)
    choices = tune_dev(run, dataset, splits, features, training, config, device, stop)
    LOGGER.info("Dev onboarding settings: %s", choices)
    for index, held_out in enumerate(splits.eval_models):
        fold = Fold(dataset, splits, held_out)
        for variant in FEATURE_NAMES:
            stop.check()
            path = run / "folds" / str(held_out) / variant
            if (path / "done.json").is_file():
                continue
            values, meta = features[variant]
            bundle_path = (prepare_bundle(path, fold, values, meta, training, device, stop) if args.smoke
                           else bundles[variant, fold.model_id])
            bundle = load_bundle(bundle_path, device)
            projection = project_fold(bundle, fold, values, meta)
            LOGGER.info("Evaluating %s held out with %s", fold.model_id, variant)
            run_fold(path, fold, variant, projection, choices[variant], config, stop)
            if variant != "semantic" and index < config["probe_folds"]:
                view = lomo_view(splits, held_out)
                target = np.concatenate((view.test_q, view.ood_q))
                axes = np.ix_(target, view.shared_models)
                probe = difficulty_probe(
                    projection.z[target], features["semantic"][0][target].astype(np.float32),
                    dataset.queries["family"].to_numpy()[target], dataset.Y[axes], dataset.mask[axes],
                    config["bootstrap_samples"], config["seed"], stop,
                )
                write_results(path / "probe.csv", pd.DataFrame(probe).assign(variant=variant, held_out=fold.model_id))
            write_json(path / "done.json", {"bundle": str(bundle_path), "encoder_version": bundle.encoder_version})
            stop.progress = True
    LOGGER.info("Aggregating Part 3 metrics and confidence intervals")
    summary = build_report(run, config, stop)
    write_json(run / "summary.json", {**summary, "smoke": args.smoke, "dev_settings": choices})
    LOGGER.info("Finished Part 3. Results: %s", run)
    stop.progress = True
    return publish_results(run, repo_id, stop)


if __name__ == "__main__":
    raise SystemExit(run_with_signals(main))
