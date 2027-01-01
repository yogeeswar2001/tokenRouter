"""Exercise the normal Part 3 entry point with saved Part 2 fold artifacts."""

import json
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import yaml

from router.common.config import load_config, plain_config
from router.common.continuation import Interrupted, Stop
from router.common.runs import write_json
from router.data.schema import RouterDataset
from router.data.splits import Splits, save_splits
from router.eval import lomo
from router.features.cache import FEATURE_NAMES, config_hash, definition, save_features
from router.models import hub
from router.models.bundle import save_bundle
from router.models.scorer import SharedScorer


def test_lomo_reuses_part_two_folds_and_resumes(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(2)
    qids = [f"q{i}" for i in range(100)]
    ids = ["dev-a", "dev-b", "held-out"]
    families = ["id"] * 80 + ["ood"] * 20
    queries = pd.DataFrame({"qid": qids, "text": qids, "family": families, "n_in_tokens": 1})
    models = pd.DataFrame({"model_id": ids, "params_b": 1, "is_open": True, "tier": "small"})
    outcomes = rng.integers(0, 2, (len(qids), len(ids)), dtype=np.uint8)
    dataset = RouterDataset(queries, models, outcomes, np.ones_like(outcomes, dtype=bool), None, None, None, "none", {})
    splits = Splits(np.arange(40), np.arange(40, 60), np.arange(60, 80), np.arange(80, 100), [0, 1], [2], 3)
    dataset_path = tmp_path / "dataset"
    dataset.save(dataset_path)
    save_splits(splits, dataset, dataset_path / "splits.json")

    feature_config = plain_config(load_config(root / "configs/features.yaml"))
    feature_config["paths"].update(processed=str(dataset_path), features=str(tmp_path / "features"))
    feature_path = tmp_path / "features.yaml"
    feature_path.write_text(yaml.safe_dump(feature_config))
    training = plain_config(load_config(root / "configs/train.yaml"))
    training["optimizer"].update(epochs=2, batch_size=16)
    training["model"].update(dimension=4, width=8)
    training_runs = tmp_path / "artifacts" / "runs"
    training["paths"]["runs"] = str(training_runs)
    train_path = tmp_path / "train.yaml"
    train_path.write_text(yaml.safe_dump(training))
    for i, variant in enumerate(FEATURE_NAMES):
        spec = definition(variant, feature_config)
        values = rng.normal(size=(len(qids), 6))
        save_features(tmp_path / "features" / variant, values, qids, spec)
        run = training_runs / f"trained-{variant}"
        save_bundle(run / "bundle", SharedScorer(6, 2, 4, width=8).eval(), ids[:2],
                    {"definition": spec, "config_hash": config_hash(spec)}, training, 1.0)
        write_json(run / "summary.json", {"smoke": False, "feature": variant, "held_out_model": ids[2]})
        record = tmp_path / "artifacts" / "cook_jobs" / f"{101 if i == 0 else 102}_{i}" / "run.json"
        write_json(record, {"stage": f"train_{variant}", "run": str(run)})

    config = plain_config(load_config(root / "configs/lomo.yaml"))
    config["paths"].update(features_config=str(feature_path), train_config=str(train_path),
                           runs=str(tmp_path / "results"))
    config.update(anchor_budgets=[5, 10], anchor_seeds=[9], dev_budget=5, calibration_budget=10,
                  reference_budget=10, bootstrap_samples=10)
    config_path = tmp_path / "lomo.yaml"
    config_path.write_text(yaml.safe_dump(config))
    script = root / "scripts/04_run_lomo.py"
    work = tmp_path / "job"
    uploads = []

    class PrivateHub:
        def create_repo(self, *, repo_id, repo_type, private, exist_ok):
            assert repo_type == "model" and private and exist_ok

        def repo_info(self, *, repo_id, repo_type):
            return SimpleNamespace(private=True)

        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            files = {Path(op.path_in_repo).name: op for op in operations}
            assert {"summary.json", "metrics.parquet", "calibration_10.png"} <= files.keys()
            assert all(op.path_in_repo.startswith("onboarding/") for op in operations)
            with ZipFile(files["evaluation_shards.zip"].path_or_fileobj) as archive:
                members = archive.namelist()
                assert len(members) == 27
                assert "folds/2/semantic/random-9/predictions.parquet" in members
                assert "folds/2/semantic/random-9/anchors.parquet" in members
                assert all(Path(member).suffix == ".parquet" for member in members)
            uploads.append(repo_id)
            return SimpleNamespace(oid="commit-hash")

    monkeypatch.setattr(hub, "HfApi", PrivateHub)
    monkeypatch.setattr(lomo, "project_path", lambda value: tmp_path / value)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    argv = [str(script), "--config", str(config_path), "--work-dir", str(work)]
    monkeypatch.setattr(sys, "argv", argv)
    main = runpy.run_path(str(script))["main"]

    class StopAfterShard(Stop):
        def check(self):
            if list((tmp_path / "results").glob("*/folds/*/*/*/done.json")):
                raise Interrupted

    with pytest.raises(Interrupted):
        main(StopAfterShard())
    shard = next((tmp_path / "results").glob("*/folds/*/*/*/done.json"))
    shard_modified = shard.stat().st_mtime_ns
    # Another experiment can finish while this job is stopped. Resume with the pinned bundles.
    shutil.copytree(training_runs / "trained-semantic", training_runs / "another-semantic-run")
    expected = {(feature, ids[2]) for feature in FEATURE_NAMES}
    with pytest.raises(ValueError, match="Multiple Part 2 bundles"):
        lomo.saved_bundles(training_runs, expected)
    assert lomo.array_bundles([101, 102]) == {
        (feature, ids[2]): training_runs / f"trained-{feature}" / "bundle" for feature in FEATURE_NAMES
    }
    assert main(Stop()) == 0
    assert shard.stat().st_mtime_ns == shard_modified
    result = Path(json.loads((work / "run.json").read_text())["run"])
    summary = json.loads((result / "summary.json").read_text())
    receipt = json.loads((result / "hub_backup.json").read_text())
    assert receipt["repo_id"] == training["hf_repo"]
    assert receipt["subfolder"] == f"onboarding/{result.name}"
    assert receipt["shards"] == 9
    assert summary["shards"] == 9
    assert summary["held_out_models"] == [ids[2]]
    assert set(summary["variants"]) == {*FEATURE_NAMES, "constant", "prior_only", "no_prior"}
    assert (result / "calibration_10.png").is_file()
    assert (result / "onboarding_curves.png").is_file()
    assert (result / "difficulty_probe.csv").is_file()
    assert (result / "label_efficiency.csv").is_file()

    semantic = result / "folds/2/semantic"
    prefill = result / "folds/2/prefill_last"
    for strategy in ("random", "stratified", "active"):
        a = pd.read_parquet(semantic / f"{strategy}-9/anchors.parquet")
        b = pd.read_parquet(prefill / f"{strategy}-9/anchors.parquet")
        if strategy == "active":
            a, b = a[a["position"] < 5], b[b["position"] < 5]
        assert a["qid"].tolist() == b["qid"].tolist()
        assert set(a["qid"]) <= set(qids[:60])
    preds = pd.read_parquet(prefill / "active-9/predictions.parquet")
    assert set(preds["qid"]) == set(qids[60:])
    assert set(preds["split"]) == {"test", "ood"}
    assert (preds["p_lcb"] <= preds["p"]).all()

    modified = (result / "summary.json").stat().st_mtime_ns
    assert main(Stop()) == 0
    assert (result / "summary.json").stat().st_mtime_ns == modified
    assert uploads == [training["hf_repo"]]

    # A completed run can be published on its own even when the dataset is unavailable.
    shutil.rmtree(dataset_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config_path), "--publish-only", str(result),
                                      "--publish-to", "owner/other-private-repo"])
    assert main(Stop()) == 0
    assert uploads == [training["hf_repo"], "owner/other-private-repo"]
