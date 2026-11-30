"""Device selection and batch retry for feature extraction."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from router.common.continuation import Stop
from router.common.runs import write_json

LOGGER = logging.getLogger(__name__)


class FeatureProgress:
    """Keep encoded rows on disk and advance a cursor after flushing them."""

    def __init__(self, directory: Path | None, stop: Stop | None) -> None:
        self.directory = directory
        self.stop = stop
        self.arrays: list[np.memmap] = []
        self.completed = 0
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            cursor = directory / "cursor.json"
            if cursor.exists():
                self.completed = json.loads(cursor.read_text(encoding="utf-8"))["completed"]

    def array(self, name: str, shape: tuple[int, ...], dtype: type) -> np.ndarray:
        if self.directory is None:
            return np.empty(shape, dtype=dtype)
        path = self.directory / f"{name}.npy"
        if path.exists() and self.completed:
            values = np.lib.format.open_memmap(path, mode="r+")
            if values.shape != shape or values.dtype != dtype:
                raise ValueError(f"Checkpoint array differs from requested shape or dtype: {path}")
        elif self.completed:
            raise FileNotFoundError(f"Missing checkpoint array: {path}")
        else:
            values = np.lib.format.open_memmap(path, mode="w+", shape=shape, dtype=dtype)
        if not 0 <= self.completed <= shape[0]:
            raise ValueError(f"Invalid checkpoint cursor at {self.directory}")
        self.arrays.append(values)
        return values

    def commit(self, completed: int) -> None:
        if self.directory is not None:
            for values in self.arrays:
                values.flush()
            write_json(self.directory / "cursor.json", {"completed": completed})
            if self.stop is not None:
                self.stop.progress = True
        self.completed = completed
        if self.stop is not None:
            self.stop.check()


def select_device(name: str) -> torch.device:
    """Select CUDA when available and honor an explicit device request."""
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a GPU allocation or set device=cpu.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    return device


def run_batches(
    count: int, batch_size: int, device: torch.device, encode: Callable[[slice], None],
    *, start: int = 0, commit: Callable[[int], None] | None = None,
) -> None:
    """Retry the same unprocessed rows with smaller batches after CUDA OOM."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    while start < count:
        stop = min(start + batch_size, count)
        try:
            encode(slice(start, stop))
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or stop - start == 1:
                raise
        else:
            start = stop
            if commit is not None:
                commit(start)
            continue
        # Let the failed call's tensors go out of scope before clearing the cache.
        batch_size = max(1, (stop - start) // 2)
        LOGGER.warning("CUDA out of memory. Retrying with batch size %d", batch_size)
        torch.cuda.empty_cache()
