"""Export retained TensorBoard MSE scalars to a compact CSV and PNG."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("event_file", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=25)
    args = parser.parse_args()

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(args.event_file))
    accumulator.Reload()
    train_values = accumulator.Scalars("Loss/train")
    validation_values = accumulator.Scalars("Loss/valid")
    rows = []
    for index, (train_value, validation_value) in enumerate(
        zip(train_values, validation_values, strict=True)
    ):
        if index % args.stride == 0 or index == len(train_values) - 1:
            rows.append((index + 1, train_value.step, train_value.value, validation_value.value))

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "step", "train_mse", "validation_mse"])
        writer.writerows(rows)

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    axis.plot([row[0] for row in rows], [row[2] for row in rows], label="Train MSE")
    axis.plot([row[0] for row in rows], [row[3] for row in rows], label="Validation MSE")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE")
    axis.set_yscale("log")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    args.png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
