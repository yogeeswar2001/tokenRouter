"""Check reproducibility and isolation along both split axes."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from router.data.schema import RouterDataset
from router.data.splits import load_splits, lomo_view, make_splits, save_splits


def _dataset(model_count: int) -> RouterDataset:
    families = np.repeat(["alpha", "beta", "gamma"], 20)
    query_count = len(families)
    return RouterDataset(
        queries=pd.DataFrame({
            "qid": [str(index) for index in range(query_count)],
            "family": families,
        }),
        models=pd.DataFrame({"model_id": [f"m{index}" for index in range(model_count)]}),
        Y=np.zeros((query_count, model_count), dtype=np.uint8),
        mask=np.ones((query_count, model_count), dtype=bool),
        tokens_in=None,
        tokens_out=None,
        cost=None,
        cost_kind="none",
        meta={},
    )


CONFIG = {
    "splits": {
        "ood_families": ["gamma"],
        "train_fraction": .7,
        "val_fraction": .1,
        "dev_model_count": 3,
        "max_eval_models": 15,
    },
}


def test_splits_and_lomo_view_are_disjoint(tmp_path: Path) -> None:
    dataset = _dataset(model_count=20)
    splits = make_splits(dataset, CONFIG, seed=42)
    assert splits.as_dict() == make_splits(dataset, CONFIG, seed=42).as_dict()
    partitions = [splits.train_q, splits.val_q, splits.test_q, splits.ood_q]
    np.testing.assert_array_equal(np.sort(np.concatenate(partitions)), np.arange(60))
    assert [len(partition) for partition in partitions] == [28, 4, 8, 20]
    for partition in partitions[:3]:
        assert set(dataset.queries["family"].iloc[partition]) == {"alpha", "beta"}
    assert set(dataset.queries["family"].iloc[splits.ood_q]) == {"gamma"}
    assert len(splits.dev_models) == 3
    assert len(splits.eval_models) == 15
    assert set(splits.dev_models).isdisjoint(splits.eval_models)

    for held_out in splits.eval_models:
        view = lomo_view(splits, held_out)
        assert set(view.shared_models) == set(range(20)) - {held_out}
        assert set(splits.dev_models) <= set(view.shared_models)
        assert set(view.train_q).isdisjoint(view.val_q)
        assert set(view.anchor_pool_q) == set(view.train_q) | set(view.val_q)
        assert set(view.anchor_pool_q).isdisjoint(view.test_q)
        assert set(view.anchor_pool_q).isdisjoint(view.ood_q)
        dataset.Y[:, held_out] = 1
        assert not dataset.Y[np.ix_(view.train_q, view.shared_models)].any()
        assert not dataset.Y[np.ix_(view.val_q, view.shared_models)].any()
        dataset.Y[:, held_out] = 0

    path = tmp_path / "splits.json"
    save_splits(splits, dataset, path)
    assert load_splits(path, dataset).as_dict() == splits.as_dict()
    dataset.queries = dataset.queries.iloc[::-1]
    with pytest.raises(ValueError, match="order"):
        load_splits(path, dataset)


@pytest.mark.parametrize(("models", "dev", "eval_count"), [(17, 3, 14), (13, 3, 10), (12, 2, 10)])
def test_smaller_pool_keeps_room_for_eval(models: int, dev: int, eval_count: int) -> None:
    splits = make_splits(_dataset(model_count=models), CONFIG, seed=42)
    assert len(splits.dev_models) == dev
    assert len(splits.eval_models) == eval_count
