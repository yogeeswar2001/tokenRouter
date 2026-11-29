"""Seed Python, NumPy and PyTorch when it is installed."""

import importlib.util
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Set reproducible seeds for the available numeric backends."""
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
