"""Fit and evaluate a scorer with explicitly supplied train and validation views."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from router.common.config import Config
from router.common.continuation import Stop
from router.common.seed import set_seed
from router.models.scorer import SharedScorer


@dataclass(frozen=True)
class TrainingRows:
    """One query partition and its aligned shared-model outcomes."""

    features: np.ndarray
    y: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class Fit:
    """Best validation checkpoint plus validation predictions and learning curve."""

    scorer: SharedScorer
    val_logits: np.ndarray
    curve: list[dict[str, float | int]]
    best_epoch: int
    best_val_loss: float


def masked_bce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute BCE only over observed cells, including their gradients."""
    return F.binary_cross_entropy_with_logits(logits[mask], targets[mask].float())


def fit_shared(
    train: TrainingRows, val: TrainingRows, config: Config, device: torch.device,
    *, checkpoint: Path | None = None, stop: Stop | None = None,
) -> Fit:
    """Train a masked scorer, select via validation log loss and restore it."""
    set_seed(config["seed"])
    settings = config["optimizer"]
    if not train.mask.any() or not val.mask.any():
        raise ValueError("Training and validation must both have observed outcomes")
    if settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["patience"] < 1:
        raise ValueError("Epochs, batch size and patience must be positive")
    model = config["model"]
    scorer = SharedScorer(
        train.features.shape[1], train.y.shape[1], model["dimension"], model["width"], model["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    x_train = torch.as_tensor(train.features, device=device)
    y_train = torch.as_tensor(train.y, device=device)
    mask_train = torch.as_tensor(train.mask, device=device)
    x_val = torch.as_tensor(val.features, device=device)
    y_val = torch.as_tensor(val.y, device=device)
    mask_val = torch.as_tensor(val.mask, device=device)
    batch_size = settings["batch_size"]
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    curve = []
    if checkpoint is not None and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        scorer.load_state_dict(saved["scorer"])
        optimizer.load_state_dict(saved["optimizer"])
        best_state, best_loss, best_epoch, curve = (
            saved["best_state"], saved["best_loss"], saved["best_epoch"], saved["curve"],
        )
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    for epoch in range(len(curve) + 1, settings["epochs"] + 1):
        if stop is not None:
            stop.check()
        if epoch - 1 - best_epoch >= settings["patience"]:
            break
        scorer.train()
        totals = torch.zeros(2, device=device)
        for rows in torch.randperm(len(x_train), device=device).split(batch_size):
            observed = mask_train[rows]
            count = observed.sum()
            if not count:
                continue
            loss = masked_bce(scorer(x_train[rows]), y_train[rows], observed)
            regularizer = settings["lambda_u"] * scorer.U.square().sum(dim=1).mean()
            regularizer += settings["lambda_b"] * scorer.b.square().mean()
            optimizer.zero_grad(set_to_none=True)
            (loss + regularizer).backward()
            optimizer.step()
            totals += torch.stack((loss.detach() * count, count))
        scorer.eval()
        with torch.no_grad():
            val_logits = torch.cat([scorer(features) for features in x_val.split(batch_size)])
            val_loss = masked_bce(val_logits, y_val, mask_val).item()
        if not np.isfinite(val_loss):
            raise RuntimeError("Validation loss became non-finite")
        curve.append({"epoch": epoch, "train_log_loss": (totals[0] / totals[1]).item(), "val_log_loss": val_loss})
        if val_loss < best_loss:
            best_epoch = epoch
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in scorer.state_dict().items()}
        if checkpoint is not None:
            with TemporaryDirectory(dir=checkpoint.parent) as staging:
                path = Path(staging) / checkpoint.name
                torch.save({
                    "scorer": scorer.state_dict(), "optimizer": optimizer.state_dict(),
                    "best_state": best_state, "best_loss": best_loss, "best_epoch": best_epoch,
                    "curve": curve, "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                }, path)
                path.replace(checkpoint)
            if stop is not None:
                stop.progress = True
        if stop is not None:
            stop.check()
    scorer.load_state_dict(best_state)
    scorer.eval()
    with torch.inference_mode():
        logits = torch.cat([scorer(features) for features in x_val.split(batch_size)]).cpu().numpy()
    return Fit(scorer, logits, curve, best_epoch, best_loss)


def project_all(scorer: SharedScorer, features: np.ndarray, batch_size: int) -> np.ndarray:
    """Cache prompt vectors in feature row order for downstream onboarding."""
    device = scorer.U.device
    with torch.inference_mode():
        return np.concatenate([
            scorer.z(torch.tensor(features[start:start + batch_size], device=device)).cpu().numpy()
            for start in range(0, len(features), batch_size)
        ])
