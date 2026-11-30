"""Bilinear query–model scorer with one vector and bias per model."""

import torch
from torch import nn

from router.models.projector import Projector


class SharedScorer(nn.Module):
    """Produce prompt vectors and logits for the requested model columns."""

    def __init__(
        self, in_features: int, model_count: int, dimension: int, width: int = 256, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.projector = Projector(in_features, dimension, width, dropout)
        self.U = nn.Parameter(torch.empty(model_count, dimension))
        self.b = nn.Parameter(torch.zeros(model_count))
        nn.init.normal_(self.U, std=0.1)

    def z(self, features: torch.Tensor) -> torch.Tensor:
        """Project prompt features into the shared latent space."""
        return self.projector(features)

    def logits(self, z: torch.Tensor, model_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the dot product with each requested model and add its bias."""
        if model_idx is None:
            return z @ self.U.T + self.b
        return z @ self.U[model_idx].T + self.b[model_idx]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Evaluate all models stored in this scorer."""
        return self.logits(self.z(features))
