"""Optional private Hugging Face backup for finished router bundles."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from router.common.runs import write_json
from router.models.bundle import BUNDLE_FILES, TrainedRouter, load_bundle

METRIC_FILES = ("summary.json", "training_curve.csv", "reliability.json", "timing.json")


def publish_bundle(run: Path, repo_id: str) -> Path:
    """Publish bundle files and available training reports in the same commit."""
    directory = run / "bundle"
    load_bundle(directory)
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id=repo_id, repo_type="model").private:
        raise ValueError("Router backups require a private Hugging Face model repository")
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
