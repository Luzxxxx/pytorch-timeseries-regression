# PyTorch Multivariate Time-Series Regression

[中文说明](README.zh-CN.md)

A compact, reproducible PyTorch regression pipeline for forecasting a scalar target from 117 multivariate historical features. The original experiment used regional COVID-19 indicators; the code is organized so the same pipeline can be applied to compatible tabular time-series datasets.

## Verified experiment evidence

| Evidence | MSE | RMSE | MAE |
|---|---:|---:|---:|
| Retained checkpoint, independently re-evaluated | **1.930** | 1.389 | 1.038 |
| Best scalar across three retained TensorBoard runs | **1.498** | — | — |

The checkpoint and raw dataset are intentionally not distributed. The historical TensorBoard best and the independently verified checkpoint result are reported separately because the retained checkpoint cannot be proven to come from the historically best run. See [`reports/verified_result.json`](reports/verified_result.json).

![Historical training and validation loss](docs/assets/learning_curve.png)

## Model

```text
117 inputs → Linear(16) → ReLU → Linear(8) → ReLU
           → Linear(4)  → ReLU → Linear(1)
```

- 2,065 trainable parameters
- Four linear layers (three hidden layers plus the output layer)
- SGD optimizer with momentum 0.9
- MSE training objective
- Seeded 80/20 train/validation split
- Early stopping and best-checkpoint persistence

## Repository improvements

- Clear separation between CSV validation, feature selection, model, metrics, training, and CLI.
- Checkpoints include architecture metadata and validation metrics.
- Prediction and evaluation reject incompatible CSV/checkpoint dimensions.
- Training history is saved as portable CSV instead of existing only in TensorBoard event files.
- Tests cover data validation, deterministic splitting, feature selection, metrics, backpropagation, and checkpoint output.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e .
```

## Usage

Inspect the default model without data:

```bash
timeseries-regression inspect
```

Train from a CSV whose final column is the target:

```bash
timeseries-regression train \
  --train-csv /path/to/train.csv \
  --config configs/mlp.json
```

Evaluate the saved checkpoint on the fixed validation split:

```bash
timeseries-regression evaluate \
  --train-csv /path/to/train.csv \
  --checkpoint artifacts/best.ckpt
```

Generate predictions from a feature-only CSV:

```bash
timeseries-regression predict \
  --test-csv /path/to/test.csv \
  --checkpoint artifacts/best.ckpt \
  --output predictions.csv
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic data and require neither the original dataset nor a GPU.

## Reproducing the historical learning curve

With the optional reporting dependencies installed:

```bash
python -m pip install -e ".[reporting]"
python scripts/export_tensorboard_curve.py /path/to/events.out.tfevents... \
  --csv reports/historical_learning_curve.csv \
  --png docs/assets/learning_curve.png
```

## Limitations

- Random row splitting is suitable for reproducing the original experiment but can leak temporal structure in strict forecasting settings. A production forecast should use a chronological or rolling split.
- The compact network is a baseline, not a claim of state-of-the-art performance.
- Results apply only to the retained files and documented split.
- Earlier resume wording described five fully connected layers, Adam, and correlation-based feature filtering. The surviving implementation uses four linear layers, SGD, and all 117 input features; this repository documents the verified implementation.

## License

MIT. The original dataset remains under its own distribution terms.

