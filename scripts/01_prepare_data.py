"""Prepare the verified data, persist splits and report model coverage."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from router.common.config import load_config, project_path, script_config
from router.common.runs import start_run, write_json, write_results
from router.common.seed import set_seed
from router.data.loaders.llmrouterbench import LLMRouterBenchLoader
from router.data.schema import RouterDataset
from router.data.splits import Splits, make_splits, save_splits

LOGGER = logging.getLogger(__name__)


def summarize(ds: RouterDataset, splits: Splits) -> dict[str, Any]:
    """Summarize the dataset and count missing outcomes by model and family."""
    families = ds.queries["family"].to_numpy()
    model_ids = ds.models["model_id"].tolist()
    cost_counts = None
    if ds.tokens_in is not None and ds.tokens_out is not None:
        known_tokens = np.isfinite(ds.tokens_in) & np.isfinite(ds.tokens_out)
        cost_counts = {
            "with_recorded_tokens": int((ds.mask & known_tokens).sum()),
            "with_flat_price": int((ds.mask & ~known_tokens).sum()),
        }
    return {
        **ds.meta,
        "queries": len(families),
        "models": len(model_ids),
        "observed_cells": int(ds.mask.sum()),
        "observed_cell_fraction": float(ds.mask.mean()),
        "queries_per_family": dict(sorted(Counter(families).items())),
        "cost_kind": ds.cost_kind,
        "proxy_cost_cells": cost_counts,
        "missing_cells_per_model": {
            model: int((~ds.mask[:, column]).sum()) for column, model in enumerate(model_ids)
        },
        "missing_cells_per_family_and_model": {
            family: {
                model: int((~ds.mask[families == family, column]).sum())
                for column, model in enumerate(model_ids)
            }
            for family in sorted(set(families))
        },
        "splits": {
            name: {"queries": len(indices), "families": dict(sorted(Counter(families[indices]).items()))}
            for name, indices in (
                ("train", splits.train_q), ("validation", splits.val_q),
                ("test", splits.test_q), ("ood", splits.ood_q),
            )
        },
        "dev_models": [model_ids[index] for index in splits.dev_models],
        "eval_models": [model_ids[index] for index in splits.eval_models],
    }


def main() -> None:
    """Create canonical files, split indices and reproducible run outputs."""
    base_config = script_config(__doc__ or "")
    config = {**base_config, "policy": load_config(project_path(base_config["paths"]["policy"]))}
    set_seed(config["seed"])
    run = start_run("prepare_data", config)
    dataset = LLMRouterBenchLoader().load(config)
    splits = make_splits(dataset, config, config["seed"])
    directory = project_path(config["paths"]["processed"])
    dataset.save(directory)
    save_splits(splits, dataset, directory / "splits.json")
    save_splits(splits, dataset, run / "splits.json")
    summary = summarize(dataset, splits)
    write_json(run / "summary.json", summary)
    write_json(project_path(config["paths"]["reports"]) / "data_summary.json", summary)

    model_count = summary["models"]
    family_rows = []
    LOGGER.info("%-18s %7s %7s %12s  %s", "Family", "Queries", "Models", "Observed", "Cost")
    for family, count in summary["queries_per_family"].items():
        mask = dataset.mask[dataset.queries["family"] == family]
        observed_models = int(mask.any(axis=0).sum())
        observed_fraction = float(mask.mean())
        family_rows.append({
            "family": family,
            "queries": count,
            "models": observed_models,
            "observed_cell_fraction": observed_fraction,
            "cost_kind": dataset.cost_kind,
        })
        LOGGER.info(
            "%-18s %7d %7d %11.2f%%  %s", family, count, observed_models,
            100 * observed_fraction, dataset.cost_kind,
        )
    results = pd.DataFrame(family_rows)
    write_results(run / "results.csv", results)
    write_results(run / "results.parquet", results)
    LOGGER.info(
        "%-18s %7d %7d %11.2f%%  %s", "Total", summary["queries"], model_count,
        100 * summary["observed_cell_fraction"], dataset.cost_kind,
    )
    LOGGER.info("Saved dataset and split indices to %s", directory)


if __name__ == "__main__":
    main()
