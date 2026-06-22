"""Regression metrics with explicit shape checks."""

from __future__ import annotations

import torch


def regression_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    if predictions.shape != targets.shape or predictions.numel() == 0:
        raise ValueError("predictions and targets must have the same non-empty shape")
    error = predictions.float() - targets.float()
    mse = error.square().mean()
    return {
        "mse": mse.item(),
        "rmse": mse.sqrt().item(),
        "mae": error.abs().mean().item(),
    }

