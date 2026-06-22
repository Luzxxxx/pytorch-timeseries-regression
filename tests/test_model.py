import unittest

import torch

from timeseries_regression.metrics import regression_metrics
from timeseries_regression.model import MLPConfig, MLPRegressor


class ModelTests(unittest.TestCase):
    def test_forward_and_backward(self) -> None:
        model = MLPRegressor(MLPConfig(input_dim=5, hidden_dims=(4, 2)))
        features = torch.randn(8, 5)
        targets = torch.randn(8)
        predictions = model(features)
        self.assertEqual(tuple(predictions.shape), (8,))
        torch.nn.functional.mse_loss(predictions, targets).backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_metrics(self) -> None:
        actual = regression_metrics(torch.tensor([1.0, 3.0]), torch.tensor([1.0, 1.0]))
        self.assertAlmostEqual(actual["mse"], 2.0)
        self.assertAlmostEqual(actual["rmse"], 2.0**0.5)
        self.assertAlmostEqual(actual["mae"], 1.0)


if __name__ == "__main__":
    unittest.main()

