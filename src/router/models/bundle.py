"""Save and verify the portable scorer used by onboarding and serving."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from router.common.config import Config, plain_config
from router.common.runs import write_json
from router.features.cache import config_hash, file_hash
from router.models.scorer import SharedScorer

BUNDLE_FILES = ("weights.safetensors", "metadata.json", "manifest.json")


@dataclass(frozen=True)
class TrainedRouter:
    """Frozen scorer, model column IDs, feature provenance and calibration."""

    scorer: SharedScorer
    metadata: Config

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(self.metadata["model_ids"])

    @property
    def temperature(self) -> float:
        return float(self.metadata["temperature"])

    @property
    def encoder_version(self) -> str:
        return str(self.metadata["encoder_version"])


def _encoder_version(scorer: SharedScorer, feature_metadata: Config) -> str:
    digest = hashlib.sha256(config_hash(feature_metadata["definition"]).encode())
    for name, tensor in sorted(scorer.projector.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_bundle(
    directory: Path, scorer: SharedScorer, model_ids: Sequence[str],
    feature_metadata: Config, config: Config, temperature: float,
) -> TrainedRouter:
    """Write a checksum-verified bundle with non-executable tensor weights."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Bundle directory already exists: {directory}")
    if (
        len(model_ids) != len(scorer.b) or len(set(model_ids)) != len(model_ids)
        or not np.isfinite(temperature) or temperature <= 0
    ):
        raise ValueError("Bundle requires unique model IDs and a positive temperature")
    metadata = {
        "format_version": 1,
        "model_ids": list(model_ids),
        "feature": plain_config(feature_metadata),
        "training_config": plain_config(config),
        "architecture": {
            "in_features": scorer.projector[1].in_features,
            "dimension": scorer.U.shape[1],
            "width": scorer.projector[1].out_features,
            "dropout": scorer.projector[3].p,
        },
        "temperature": temperature,
        "encoder_version": _encoder_version(scorer, feature_metadata),
    }
    state = {key: tensor.detach().cpu().contiguous() for key, tensor in scorer.state_dict().items()}
    with TemporaryDirectory(dir=directory.parent) as staging:
        stage = Path(staging) / "bundle"
        stage.mkdir()
        save_file(state, stage / "weights.safetensors")
        write_json(stage / "metadata.json", metadata)
        write_json(stage / "manifest.json", {
            "sha256": {name: file_hash(stage / name) for name in BUNDLE_FILES[:-1]},
        })
        bundle = load_bundle(stage)
        stage.rename(directory)
    return bundle


def load_bundle(directory: Path, device: str | torch.device = "cpu") -> TrainedRouter:
    """Check checksums and encoder version before returning a frozen scorer."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    for name in BUNDLE_FILES[:-1]:
        if manifest.get(name) != file_hash(directory / name):
            raise ValueError(f"Bundle checksum mismatch for {name}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata["format_version"] != 1:
        raise ValueError("Unsupported router bundle version")
    model_ids = metadata["model_ids"]
    if len(model_ids) != len(set(model_ids)) or not np.isfinite(metadata["temperature"]) or metadata["temperature"] <= 0:
        raise ValueError("Invalid bundle metadata")
    scorer = SharedScorer(model_count=len(model_ids), **metadata["architecture"])
    state = load_file(directory / "weights.safetensors", device="cpu")
    scorer.load_state_dict(state)
    if _encoder_version(scorer, metadata["feature"]) != metadata["encoder_version"]:
        raise ValueError("Bundle encoder version does not match the projector and feature definition")
    return TrainedRouter(scorer.requires_grad_(False).eval().to(device), metadata)
