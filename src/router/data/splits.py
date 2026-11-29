"""Build deterministic query splits and explicit leave-one-model-out views."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from router.common.config import Config
from router.common.runs import write_json
from router.data.schema import RouterDataset

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Splits:
    """Query positions and model roles for a canonical dataset."""

    train_q: np.ndarray
    val_q: np.ndarray
    test_q: np.ndarray
    ood_q: np.ndarray
    dev_models: list[int]
    eval_models: list[int]
    model_count: int

    def as_dict(self) -> dict[str, Any]:
        """Return explicit indices in a portable representation."""
        return {
            "train_q": self.train_q.tolist(),
            "val_q": self.val_q.tolist(),
            "test_q": self.test_q.tolist(),
            "ood_q": self.ood_q.tolist(),
            "dev_models": self.dev_models,
            "eval_models": self.eval_models,
            "model_count": self.model_count,
        }


@dataclass(frozen=True)
class LomoView:
    """Queries and model columns accessible during one held-out fold."""

    shared_models: np.ndarray
    train_q: np.ndarray
    val_q: np.ndarray
    anchor_pool_q: np.ndarray
    test_q: np.ndarray
    ood_q: np.ndarray


def make_splits(ds: RouterDataset, cfg: Config, seed: int) -> Splits:
    """Hold out entire families and stratify the remaining queries by source."""
    settings = cfg["splits"]
    train_fraction = settings["train_fraction"]
    val_fraction = settings["val_fraction"]
    if train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a positive test fraction")
    families = ds.queries["family"].to_numpy()
    available = set(families)
    ood_families = set(settings["ood_families"])
    if not 1 <= len(ood_families) <= 2 or not ood_families < available:
        raise ValueError(f"Hold out one or two available families and leave at least one: {sorted(available)}")
    query_rng, model_rng = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)]
    train, val, test = [], [], []
    for family in sorted(available - ood_families):
        indices = query_rng.permutation(np.flatnonzero(families == family))
        size = len(indices)
        train_size = round(size * train_fraction)
        val_size = round(size * val_fraction)
        if size >= 3:
            train_size = max(1, min(size - 2, train_size))
            val_size = max(1, min(size - train_size - 1, val_size))
        train.extend(indices[:train_size])
        val.extend(indices[train_size:train_size + val_size])
        test.extend(indices[train_size + val_size:])
    if not (train and val and test):
        raise ValueError("Too few in-distribution queries for nonempty train, validation and test splits")

    model_count = len(ds.models)
    if model_count < 2:
        raise ValueError("Leave-one-model-out requires at least two models")
    dev_count = min(settings["dev_model_count"], max(1, model_count - 10), model_count - 1)
    model_order = model_rng.permutation(model_count).tolist()
    dev = model_order[:dev_count]
    evaluation = model_order[dev_count:dev_count + settings["max_eval_models"]]
    LOGGER.info("Held-out query families: %s", ", ".join(sorted(ood_families)))
    return Splits(
        train_q=np.array(sorted(train), dtype=np.int64),
        val_q=np.array(sorted(val), dtype=np.int64),
        test_q=np.array(sorted(test), dtype=np.int64),
        ood_q=np.flatnonzero(np.isin(families, sorted(ood_families))),
        dev_models=dev,
        eval_models=evaluation,
        model_count=model_count,
    )


def lomo_view(splits: Splits, held_out: int) -> LomoView:
    """Exclude the held-out column from shared fitting and calibration."""
    if not 0 <= held_out < splits.model_count:
        raise IndexError(f"Held-out model index out of bounds: {held_out}")
    shared = np.delete(np.arange(splits.model_count), held_out)
    return LomoView(
        shared_models=shared,
        train_q=splits.train_q,
        val_q=splits.val_q,
        anchor_pool_q=np.sort(np.concatenate((splits.train_q, splits.val_q))),
        test_q=splits.test_q,
        ood_q=splits.ood_q,
    )


def save_splits(splits: Splits, ds: RouterDataset, path: Path) -> None:
    """Persist the exact query and model order the split indices refer to."""
    write_json(path, {
        **splits.as_dict(),
        "qids": ds.queries["qid"].tolist(),
        "model_ids": ds.models["model_id"].tolist(),
    })


def load_splits(path: Path, ds: RouterDataset) -> Splits:
    """Read persisted indices and verify the query and model order."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["qids"] != ds.queries["qid"].tolist() or saved["model_ids"] != ds.models["model_id"].tolist():
        raise ValueError("Split metadata does not match the dataset query or model order")
    if saved["model_count"] != len(ds.models):
        raise ValueError("Split metadata does not match the dataset model count")
    return Splits(
        train_q=np.array(saved["train_q"], dtype=np.int64),
        val_q=np.array(saved["val_q"], dtype=np.int64),
        test_q=np.array(saved["test_q"], dtype=np.int64),
        ood_q=np.array(saved["ood_q"], dtype=np.int64),
        dev_models=saved["dev_models"],
        eval_models=saved["eval_models"],
        model_count=saved["model_count"],
    )
