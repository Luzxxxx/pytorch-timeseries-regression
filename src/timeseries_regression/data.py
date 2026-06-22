"""CSV validation, deterministic splitting, and PyTorch datasets."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class RegressionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, features: np.ndarray, targets: np.ndarray | None = None) -> None:
        if features.ndim != 2 or features.shape[0] == 0:
            raise ValueError("features must be a non-empty two-dimensional array")
        if not np.isfinite(features).all():
            raise ValueError("features contain NaN or infinite values")
        if targets is not None and (targets.ndim != 1 or len(targets) != len(features)):
            raise ValueError("targets must be one-dimensional and match the feature rows")
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.targets = None if targets is None else torch.as_tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.targets is None:
            return self.features[index]
        return self.features[index], self.targets[index]


def read_numeric_csv(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"CSV contains no data rows: {path}")
    try:
        values = frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"CSV contains nonnumeric columns: {path}") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"CSV contains NaN or infinite values: {path}")
    return values


def deterministic_split(
    rows: np.ndarray, *, valid_ratio: float = 0.2, seed: int = 5201314
) -> tuple[np.ndarray, np.ndarray]:
    if rows.ndim != 2 or len(rows) < 2:
        raise ValueError("rows must be a two-dimensional array with at least two samples")
    if not 0 < valid_ratio < 1:
        raise ValueError("valid_ratio must be between zero and one")
    validation_size = int(valid_ratio * len(rows))
    if validation_size == 0:
        raise ValueError("validation split would be empty")
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(rows), generator=generator).numpy()
    validation_indices = permutation[:validation_size]
    training_indices = permutation[validation_size:]
    return rows[training_indices], rows[validation_indices]


def separate_target(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if rows.shape[1] < 2:
        raise ValueError("training rows must contain at least one feature and one target")
    return rows[:, :-1], rows[:, -1]


def select_features(features: np.ndarray, indices: Sequence[int] | None = None) -> np.ndarray:
    if indices is None:
        return features
    selected = list(indices)
    if not selected:
        raise ValueError("feature index list cannot be empty")
    if min(selected) < 0 or max(selected) >= features.shape[1]:
        raise ValueError("feature index is outside the available columns")
    return features[:, selected]

