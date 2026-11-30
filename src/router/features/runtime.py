"""Device selection and batch retry for feature extraction."""

import logging
from collections.abc import Callable

import torch

LOGGER = logging.getLogger(__name__)


def select_device(name: str) -> torch.device:
    """Select CUDA when available and honor an explicit device request."""
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a GPU allocation or set device=cpu.")
    return device


def run_batches(
    count: int, batch_size: int, device: torch.device, encode: Callable[[slice], None]
) -> None:
    """Retry the same unprocessed rows with smaller batches after CUDA OOM."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    start = 0
    while start < count:
        stop = min(start + batch_size, count)
        try:
            encode(slice(start, stop))
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or stop - start == 1:
                raise
        else:
            start = stop
            continue
        # Let the failed call's tensors go out of scope before clearing the cache.
        batch_size = max(1, (stop - start) // 2)
        LOGGER.warning("CUDA out of memory. Retrying with batch size %d", batch_size)
        torch.cuda.empty_cache()
