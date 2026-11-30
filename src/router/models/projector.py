"""Trainable projector shared by every candidate model."""

import torch
from torch import nn


class Projector(nn.Sequential):
    """Map cached features to a compact prompt representation."""

    def __init__(self, in_features: int, dimension: int, width: int = 256, dropout: float = 0.1) -> None:
        super().__init__(
            nn.LayerNorm(in_features), nn.Linear(in_features, width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, dimension),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Project features stored as fp16 using the float32 training weights."""
        return super().forward(inputs.float())
