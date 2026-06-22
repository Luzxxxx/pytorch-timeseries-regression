"""Checkpoint-compatible multilayer perceptron regressor."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class MLPConfig:
    input_dim: int = 117
    hidden_dims: tuple[int, ...] = (16, 8, 4)

    def as_dict(self) -> dict[str, int | list[int]]:
        values = asdict(self)
        values["hidden_dims"] = list(self.hidden_dims)
        return values


class MLPRegressor(nn.Module):
    def __init__(self, config: MLPConfig | None = None) -> None:
        super().__init__()
        config = config or MLPConfig()
        if config.input_dim < 1 or not config.hidden_dims or min(config.hidden_dims) < 1:
            raise ValueError("model dimensions must be positive")
        self.config = config
        dimensions = (config.input_dim, *config.hidden_dims, 1)
        layers: list[nn.Module] = []
        for input_dim, output_dim in zip(dimensions[:-2], dimensions[1:-1], strict=True):
            layers.extend((nn.Linear(input_dim, output_dim), nn.ReLU()))
        layers.append(nn.Linear(dimensions[-2], dimensions[-1]))
        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Expected [batch, {self.config.input_dim}] features, "
                f"received {tuple(features.shape)}"
            )
        return self.layers(features).squeeze(1)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
