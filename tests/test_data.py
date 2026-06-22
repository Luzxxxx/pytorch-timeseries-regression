import tempfile
import unittest
from pathlib import Path

import numpy as np

from timeseries_regression.data import (
    RegressionDataset,
    deterministic_split,
    read_numeric_csv,
    select_features,
    separate_target,
)


class DataTests(unittest.TestCase):
    def test_split_is_deterministic_and_complete(self) -> None:
        rows = np.arange(60, dtype=np.float32).reshape(20, 3)
        first = deterministic_split(rows, valid_ratio=0.2, seed=7)
        second = deterministic_split(rows, valid_ratio=0.2, seed=7)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(len(first[0]), 16)
        self.assertEqual(len(first[1]), 4)

    def test_target_selection_and_dataset(self) -> None:
        rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        features, targets = separate_target(rows)
        selected = select_features(features, [1])
        dataset = RegressionDataset(selected, targets)
        self.assertEqual(tuple(dataset[0][0].shape), (1,))
        self.assertEqual(dataset[1][1].item(), 6.0)

    def test_csv_rejects_nonnumeric_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("x,y\n1,hello\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonnumeric"):
                read_numeric_csv(path)


if __name__ == "__main__":
    unittest.main()

