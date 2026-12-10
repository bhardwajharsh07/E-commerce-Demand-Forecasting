
import unittest

import pandas as pd

from src.components.prediction_pipeline import DemandPredictor


class TestDemandPredictor(unittest.TestCase):

    def setUp(self):

        self.predictor = DemandPredictor()

        dates = pd.date_range(
            start="2024-01-01",
            periods=35,
            freq="D"
        )

        self.history = pd.DataFrame({
            "Product Card Id": ["1001"] * 35,
            "date": dates,
            "Order Item Quantity": range(1, 36),
            "Category Name": ["Sports"] * 35,
            "Department Name": ["Fitness"] * 35,
            "Product Price": [100.0] * 35
        })

    def test_feature_generation(self):

        features = self.predictor.prepare_features(
            self.history,
            "1001",
            "2024-02-05"
        )

        self.assertEqual(
            list(features.columns),
            self.predictor.feature_columns
        )

        self.assertEqual(features.iloc[0]["lag_1"], 35)

        self.assertEqual(features.iloc[0]["lag_7"], 29)

        self.assertEqual(
            features.iloc[0]["rolling_mean_7"],
            32
        )

        self.assertEqual(
            features.iloc[0]["history_days"],
            35
        )

    def test_unknown_product(self):

        with self.assertRaises(ValueError):

            self.predictor.prepare_features(
                self.history,
                "9999",
                "2024-02-05"
            )

    def test_invalid_forecast_date(self):

        with self.assertRaises(ValueError):

            self.predictor.prepare_features(
                self.history,
                "1001",
                "2024-02-06"
            )

    def test_insufficient_history(self):

        short_history = self.history.head(20)

        with self.assertRaises(ValueError):

            self.predictor.prepare_features(
                short_history,
                "1001",
                "2024-01-21"
            )


if __name__ == "__main__":
    unittest.main()
