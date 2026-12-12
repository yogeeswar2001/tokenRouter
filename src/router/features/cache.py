"""Persist and validate query-ordered feature sets."""

from __future__ import annotations

import fcntl
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from router.common.config import Config, plain_config, project_path
from router.common.runs import write_json
from router.data.splits import Splits
from router.features.prompt import PROMPT_FORMAT_VERSION

FEATURE_NAMES = ("semantic", "prefill_last", "prefill_multi")


def definition(name: str, config: Config) -> dict[str, Any]:
    """Return the encoder, revision and settings that define a feature vector."""
    if name not in FEATURE_NAMES:
        raise ValueError(f"Unknown feature set: {name}")
    source = config["semantic" if name == "semantic" else "prefill"]
    definition = {
        "name": name, "model": source["model"], "revision": source["revision"],
        "prompt_format": PROMPT_FORMAT_VERSION,
    }
    if name == "semantic":
        return {**definition, "pooling": "sentence-transformers", "normalize_embeddings": True}
    return {
        **definition,
        "max_length": source["max_length"], "head_tokens": source["head_tokens"],
        **({"token_chunk_size": source["token_chunk_size"]} if source.get("token_chunk_size") else {}),
        "layers": ["final"] if name == "prefill_last" else list(source["layers"]),
        "pooling": ["last"] if name == "prefill_last" else ["last", "masked_mean"],
        "final_layer_norm": True,
    }


def config_hash(config: Config) -> str:
    """Hash a serializable configuration independently of mapping order."""
    encoded = json.dumps(plain_config(config), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> str:
    """Compute a file's SHA-256 without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_root(config: Config, smoke: bool) -> Path:
    """Keep quick checks separate from the full dataset cache."""
    root = project_path(config["paths"]["features"])
    return root.with_name(f"{root.name}_smoke") if smoke else root


def query_rows(splits: Splits, count: int, config: Config, smoke: bool) -> np.ndarray:
    """Return all rows or a deterministic sample that covers each query split."""
    if not smoke:
        return np.arange(count)
    rng = np.random.default_rng(config["seed"])
    limit = config["smoke_rows_per_split"]
    if limit < 1:
        raise ValueError("smoke_rows_per_split must be positive")
    return np.sort(np.concatenate([
        rng.choice(rows, size=min(limit, len(rows)), replace=False)
        for rows in (splits.train_q, splits.val_q, splits.test_q, splits.ood_q)
    ]))


def save_features(
    directory: Path, array: np.ndarray, qids: Sequence[str], spec: Config,
    details: Config | None = None,
) -> None:
    """Save finite fp16 features and publish the manifest last."""
    values = np.asarray(array, dtype=np.float16)
    if values.ndim != 2 or len(values) != len(qids) or not np.isfinite(values).all():
        raise ValueError("Expected one finite feature vector per query ID")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging:
        staged = Path(staging) / "features.npy"
        np.save(staged, values, allow_pickle=False)
        checksum = file_hash(staged)
        with (directory / ".write.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            staged.replace(directory / staged.name)
            write_json(directory / "meta.json", {
                "definition": plain_config(spec), "config_hash": config_hash(spec),
                "qids": list(qids), "shape": list(values.shape), "dtype": "float16",
                "sha256": checksum, "details": plain_config(details or {}),
            })


def load_features(
    directory: Path, qids: Sequence[str], spec: Config
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reject stale configuration, misordered rows and corrupt feature files."""
    with (directory / ".write.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta["qids"] != list(qids):
            raise ValueError(f"Feature query ID order mismatch in {directory}")
        if meta["config_hash"] != config_hash(spec) or config_hash(meta["definition"]) != meta["config_hash"]:
            raise ValueError(f"Feature configuration mismatch in {directory}")
        path = directory / "features.npy"
        if file_hash(path) != meta["sha256"]:
            raise ValueError(f"Feature checksum mismatch in {directory}")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        values.ndim != 2 or len(values) != len(qids) or values.dtype != np.float16
        or list(values.shape) != meta["shape"] or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid feature array in {directory}")
    return values, meta
