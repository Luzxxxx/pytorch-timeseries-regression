import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from timeseries_regression.data import RegressionDataset
from timeseries_regression.model import MLPConfig, MLPRegressor
from timeseries_regression.training import train


class TrainingTests(unittest.TestCase):
    def test_tiny_training_writes_checkpoint_and_history(self) -> None:
        generator = np.random.default_rng(3)
        features = generator.normal(size=(32, 3)).astype(np.float32)
        targets = (features[:, 0] * 0.5 - features[:, 1]).astype(np.float32)
        loader = DataLoader(RegressionDataset(features, targets), batch_size=8)
        model = MLPRegressor(MLPConfig(input_dim=3, hidden_dims=(6, 3)))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.ckpt"
            history = Path(directory) / "history.csv"
            rows = train(
                model,
                loader,
                loader,
                device=torch.device("cpu"),
                output_path=checkpoint,
                history_path=history,
                epochs=2,
                learning_rate=0.01,
                momentum=0.0,
                patience=2,
            )
            payload = torch.load(checkpoint, weights_only=True)
            self.assertTrue(history.is_file())
        self.assertEqual(len(rows), 2)
        self.assertIn("model_config", payload)
        self.assertIn("metrics", payload)


if __name__ == "__main__":
    unittest.main()

