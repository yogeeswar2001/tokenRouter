"""Optional private Hugging Face backup for finished router bundles."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download

from router.common.runs import write_json
from router.models.bundle import BUNDLE_FILES, TrainedRouter, load_bundle


def publish_bundle(run: Path, repo_id: str) -> Path:
    """Upload explicit bundle files and retain a pinned publication receipt."""
    directory = run / "bundle"
    load_bundle(directory)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN in the upload environment")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id=repo_id, repo_type="model").private:
        raise ValueError("Router backups require a private Hugging Face model repository")
    subfolder = f"runs/{run.name}"
    commit = api.upload_folder(
        repo_id=repo_id, repo_type="model", folder_path=directory,
        path_in_repo=subfolder, allow_patterns=list(BUNDLE_FILES),
        commit_message=f"Back up router bundle {run.name}",
    )
    receipt = run / "hub_backup.json"
    write_json(receipt, {"repo_id": repo_id, "subfolder": subfolder, "revision": commit.oid})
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
                filename=name, revision=source["revision"], token=os.environ.get("HF_TOKEN"),
            )
            shutil.copyfile(file, stage / name)
        bundle = load_bundle(stage)
        stage.rename(directory)
    return bundle
