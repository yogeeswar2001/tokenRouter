"""Canonical benchmark data and its on-disk representation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import fcntl
import numpy as np
import pandas as pd

CostKind = Literal["real", "proxy", "none"]


@dataclass
class RouterDataset:
    """Prompts, model metadata and aligned outcome, usage and cost arrays."""

    queries: pd.DataFrame
    models: pd.DataFrame
    Y: np.ndarray
    mask: np.ndarray
    tokens_in: np.ndarray | None
    tokens_out: np.ndarray | None
    cost: np.ndarray | None
    cost_kind: CostKind
    meta: dict[str, Any]

    def validate(self) -> None:
        """Check the public data contract before storage or consumption."""
        for frame, columns, key in (
            (self.queries, {"qid", "text", "family", "n_in_tokens"}, "qid"),
            (self.models, {"model_id", "params_b", "is_open", "tier"}, "model_id"),
        ):
            if not columns <= set(frame.columns):
                raise ValueError(f"Missing columns: {sorted(columns - set(frame.columns))}")
            if frame.empty or frame[key].isna().any() or not frame[key].is_unique:
                raise ValueError(f"Expected unique, nonempty {key} values")
        if self.queries["text"].str.strip().fillna("").eq("").any():
            raise ValueError("Every query needs prompt text")
        shape = len(self.queries), len(self.models)
        if self.Y.shape != shape or self.mask.shape != shape:
            raise ValueError(f"Expected Y and mask of shape {shape}")
        if self.Y.dtype != np.uint8 or self.mask.dtype != np.bool_:
            raise ValueError("Y must be uint8 and mask must be boolean")
        if np.any(self.Y[self.mask] > 1):
            raise ValueError("Observed outcomes must be binary")
        if np.any(self.mask.sum(axis=1) < self.meta.get("min_models", 1)):
            raise ValueError("A query has insufficient observed model outcomes")
        if self.cost_kind not in ("real", "proxy", "none"):
            raise ValueError(f"Unknown cost kind: {self.cost_kind}")
        if (self.cost is None) != (self.cost_kind == "none"):
            raise ValueError("Cost array does not match cost kind")
        for name in ("tokens_in", "tokens_out", "cost"):
            array = getattr(self, name)
            if array is not None and (array.shape != shape or array.dtype != np.float32):
                raise ValueError(f"{name} must be a float32 array of shape {shape}")
        if self.cost is not None:
            observed_cost = self.cost[self.mask]
            if not np.isfinite(observed_cost).all() or np.any(observed_cost < 0):
                raise ValueError("Observed costs must be finite and nonnegative")

    def save(self, directory: Path) -> None:
        """Stage the files and commit a manifest after publishing the payload."""
        self.validate()
        directory.mkdir(parents=True, exist_ok=True)
        names = ("queries.parquet", "models.parquet", "arrays.npz")
        arrays = {"Y": self.Y, "mask": self.mask}
        arrays.update({
            name: value for name in ("tokens_in", "tokens_out", "cost")
            if (value := getattr(self, name)) is not None
        })
        with TemporaryDirectory(dir=directory) as stage:
            staging = Path(stage)
            self.queries.to_parquet(staging / names[0], index=False, engine="pyarrow")
            self.models.to_parquet(staging / names[1], index=False, engine="pyarrow")
            np.savez_compressed(staging / names[2], **arrays)
            manifest = {
                **self.meta,
                "cost_kind": self.cost_kind,
                "files_sha256": {
                    name: hashlib.sha256((staging / name).read_bytes()).hexdigest()
                    for name in names
                },
            }
            (staging / "meta.json").write_text(
                json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            with (directory / ".write.lock").open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for name in (*names, "meta.json"):
                    (staging / name).replace(directory / name)

    @classmethod
    def load(cls, directory: Path) -> RouterDataset:
        """Reload the dataset and reject incomplete or mismatched payloads."""
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        file_hashes = meta.pop("files_sha256")

        def read_payload(name: str) -> BytesIO:
            contents = (directory / name).read_bytes()
            if hashlib.sha256(contents).hexdigest() != file_hashes[name]:
                raise ValueError(f"{name} does not match the processed dataset manifest")
            return BytesIO(contents)

        queries = pd.read_parquet(read_payload("queries.parquet"), engine="pyarrow")
        models = pd.read_parquet(read_payload("models.parquet"), engine="pyarrow")
        with np.load(read_payload("arrays.npz"), allow_pickle=False) as archive:
            dataset = cls(
                queries=queries,
                models=models,
                Y=archive["Y"],
                mask=archive["mask"],
                tokens_in=archive.get("tokens_in"),
                tokens_out=archive.get("tokens_out"),
                cost=archive.get("cost"),
                cost_kind=meta.pop("cost_kind"),
                meta=meta,
            )
        dataset.validate()
        return dataset
