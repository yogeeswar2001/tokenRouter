"""Optional private Hugging Face backups for training and onboarding runs."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from router.common.runs import write_json
from router.models.bundle import BUNDLE_FILES, TrainedRouter, load_bundle

METRIC_FILES = ("summary.json", "training_curve.csv", "reliability.json", "timing.json")
ONBOARDING_REPORTS = (
    "summary.json", "findings.json", "metrics.parquet", "per_model_metrics.csv",
    "confidence_intervals.csv", "label_efficiency.csv", "onboarding_curves.png",
    "dev_settings.json", "dev_scores.csv",
)


def private_model_repo(repo_id: str) -> HfApi:
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id=repo_id, repo_type="model").private:
        raise ValueError("Router backups require a private Hugging Face model repository")
    return api


def publish_bundle(run: Path, repo_id: str) -> Path:
    """Publish bundle files and available training reports in the same commit."""
    directory = run / "bundle"
    load_bundle(directory)
    api = private_model_repo(repo_id)
    subfolder = f"runs/{run.name}"
    metrics = [name for name in METRIC_FILES if (run / name).is_file()]
    files = {name: directory / name for name in BUNDLE_FILES}
    files.update({f"metrics/{name}": run / name for name in metrics})
    commit = api.create_commit(
        repo_id=repo_id, repo_type="model",
        operations=[
            CommitOperationAdd(path_in_repo=f"{subfolder}/{name}", path_or_fileobj=path)
            for name, path in files.items()
        ],
        commit_message=f"Back up router run {run.name}",
    )
    receipt = run / "hub_backup.json"
    write_json(receipt, {
        "repo_id": repo_id, "subfolder": subfolder, "revision": commit.oid,
        "metrics": [f"metrics/{name}" for name in metrics],
    })
    return receipt


def publish_onboarding(run: Path, repo_id: str) -> Path:
    """Publish final reports and an archive of the completed evaluation shards."""
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Onboarding run has no final summary: {run}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("smoke") is not False:
        raise ValueError(f"Expected a completed full onboarding run: {run}")
    shards = sorted((run / "folds").glob("*/*/*/done.json"))
    if not shards or len(shards) != summary.get("shards"):
        raise ValueError(f"Completed shard count disagrees with the final summary: {run}")
    reports = [run / name for name in ONBOARDING_REPORTS]
    optional_reports = ("calibration.csv", "difficulty_probe.csv", "git_hash.txt")
    reports.extend(run / name for name in optional_reports if (run / name).is_file())
    reports.extend(sorted(run.glob("calibration_*.png")))
    shard_files = [marker.parent / name for marker in shards
                   for name in ("predictions.parquet", "anchors.parquet", "metrics.parquet")]
    for path in (*reports, *shard_files):
        if not path.is_file():
            raise FileNotFoundError(path)

    api = private_model_repo(repo_id)
    subfolder = f"onboarding/{run.name}"
    with TemporaryDirectory(dir=run, prefix=".hub-") as staging:
        archive_path = Path(staging) / "evaluation_shards.zip"
        with ZipFile(archive_path, "w") as archive:
            for path in shard_files:
                archive.write(path, path.relative_to(run).as_posix())
        files = [*reports, archive_path]
        commit = api.create_commit(
            repo_id=repo_id, repo_type="model",
            operations=[CommitOperationAdd(path_in_repo=f"{subfolder}/{path.name}", path_or_fileobj=path)
                        for path in files],
            commit_message=f"Back up onboarding run {run.name}",
        )
    receipt = run / "hub_backup.json"
    write_json(receipt, {
        "repo_id": repo_id, "subfolder": subfolder, "revision": commit.oid,
        "files": [path.name for path in files], "shards": len(shards),
    })
    return receipt


def restore_bundle(receipt: Path, directory: Path) -> TrainedRouter:
    """Restore a pinned Hub snapshot and verify it before publishing locally."""
    source = json.loads(receipt.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
        raise ValueError("Backup receipt must pin a full Hub commit hash")
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Restore directory already exists: {directory}")
    with TemporaryDirectory(dir=directory.parent) as staging:
        stage = Path(staging) / "bundle"
        stage.mkdir()
        for name in BUNDLE_FILES:
            file = hf_hub_download(
                repo_id=source["repo_id"], repo_type="model", subfolder=source["subfolder"],
                filename=name, revision=source["revision"],
            )
            shutil.copyfile(file, stage / name)
        bundle = load_bundle(stage)
        stage.rename(directory)
    return bundle
