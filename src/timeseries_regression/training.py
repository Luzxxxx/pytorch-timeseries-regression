"""Training loop, early stopping, checkpointing, and evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import regression_metrics
from .model import MLPRegressor


def evaluate(
    model: MLPRegressor, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for features, target in loader:
            prediction = model(features.to(device))
            predictions.append(prediction.cpu())
            targets.append(target.cpu())
    return regression_metrics(torch.cat(predictions), torch.cat(targets))


def train(
    model: MLPRegressor,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    device: torch.device,
    output_path: Path,
    history_path: Path,
    epochs: int,
    learning_rate: float,
    momentum: float,
    patience: int,
) -> list[dict[str, float | int]]:
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    criterion = nn.MSELoss()
    best_mse = float("inf")
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(features)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * targets.numel()
            sample_count += targets.numel()

        validation = evaluate(model, validation_loader, device)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_mse": loss_sum / sample_count,
            "validation_mse": validation["mse"],
            "validation_rmse": validation["rmse"],
            "validation_mae": validation["mae"],
        }
        history.append(row)
        if validation["mse"] < best_mse:
            best_mse = validation["mse"]
            stale_epochs = 0
            torch.save(
                {
                    "format_version": 1,
                    "model_config": model.config.as_dict(),
                    "model_state": model.state_dict(),
                    "metrics": validation,
                },
                output_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return history

