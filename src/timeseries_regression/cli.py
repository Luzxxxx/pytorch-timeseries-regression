"""Command-line interface for inspection, training, evaluation, and prediction."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import RegressionDataset, deterministic_split, read_numeric_csv, separate_target
from .model import MLPConfig, MLPRegressor
from .training import evaluate, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyTorch multivariate regression")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Print model architecture")
    inspect_parser.add_argument("--input-dim", type=int, default=117)

    train_parser = subparsers.add_parser(
        "train", help="Train from a CSV whose last column is the target"
    )
    train_parser.add_argument("--train-csv", type=Path, required=True)
    train_parser.add_argument("--config", type=Path, default=Path("configs/mlp.json"))
    train_parser.add_argument("--output", type=Path, default=Path("artifacts/best.ckpt"))
    train_parser.add_argument("--history", type=Path, default=Path("artifacts/history.csv"))
    train_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a checkpoint on the fixed split"
    )
    evaluate_parser.add_argument("--train-csv", type=Path, required=True)
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument("--batch-size", type=int, default=256)
    evaluate_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    predict_parser = subparsers.add_parser(
        "predict", help="Write predictions for a feature-only CSV"
    )
    predict_parser.add_argument("--test-csv", type=Path, required=True)
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    return parser


def inspect_model(args: argparse.Namespace) -> int:
    model = MLPRegressor(MLPConfig(input_dim=args.input_dim))
    print(model)
    print(f"parameters={model.parameter_count:,}")
    return 0


def load_portfolio_checkpoint(path: Path, device: torch.device) -> tuple[MLPRegressor, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_config", "model_state"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Checkpoint is missing portfolio metadata: {sorted(missing)}")
    values = payload["model_config"]
    config = MLPConfig(input_dim=values["input_dim"], hidden_dims=tuple(values["hidden_dims"]))
    model = MLPRegressor(config).to(device)
    model.load_state_dict(payload["model_state"])
    return model, payload


def train_model(args: argparse.Namespace) -> int:
    values = json.loads(args.config.read_text(encoding="utf-8"))
    rows = read_numeric_csv(args.train_csv)
    training_rows, validation_rows = deterministic_split(
        rows, valid_ratio=float(values["valid_ratio"]), seed=int(values["seed"])
    )
    x_train, y_train = separate_target(training_rows)
    x_validation, y_validation = separate_target(validation_rows)
    batch_size = int(values["batch_size"])
    generator = torch.Generator().manual_seed(int(values["seed"]))
    train_loader = DataLoader(
        RegressionDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        RegressionDataset(x_validation, y_validation), batch_size=batch_size
    )
    device = torch.device(args.device)
    model = MLPRegressor(
        MLPConfig(input_dim=x_train.shape[1], hidden_dims=tuple(values["hidden_dims"]))
    ).to(device)
    history = train(
        model,
        train_loader,
        validation_loader,
        device=device,
        output_path=args.output,
        history_path=args.history,
        epochs=int(values["epochs"]),
        learning_rate=float(values["learning_rate"]),
        momentum=float(values["momentum"]),
        patience=int(values["early_stopping_patience"]),
    )
    print(json.dumps(history[-1], indent=2))
    return 0


def evaluate_model(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    model, _ = load_portfolio_checkpoint(args.checkpoint, device)
    rows = read_numeric_csv(args.train_csv)
    _, validation_rows = deterministic_split(rows)
    features, targets = separate_target(validation_rows)
    if features.shape[1] != model.config.input_dim:
        raise ValueError("CSV feature dimension does not match the checkpoint")
    loader = DataLoader(RegressionDataset(features, targets), batch_size=args.batch_size)
    print(json.dumps(evaluate(model, loader, device), indent=2))
    return 0


def predict(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_portfolio_checkpoint(args.checkpoint, device)
    features = read_numeric_csv(args.test_csv)
    if features.shape[1] != model.config.input_dim:
        raise ValueError("CSV feature dimension does not match the checkpoint")
    loader = DataLoader(RegressionDataset(features), batch_size=256)
    values: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            values.append(model(batch.to(device)).cpu().numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "Prediction"])
        writer.writerows(enumerate(np.concatenate(values)))
    print(f"wrote {sum(len(value) for value in values)} predictions to {args.output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "inspect":
            return inspect_model(args)
        if args.command == "train":
            return train_model(args)
        if args.command == "evaluate":
            return evaluate_model(args)
        return predict(args)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
