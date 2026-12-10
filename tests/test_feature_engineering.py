
import unittest

import pandas as pd

from src.components.feature_engineering import FeatureEngineering
from src.components.final_forecasting import FinalForecaster


class TestFeatureEngineering(unittest.TestCase):

    def setUp(self):
        self.engineer = FeatureEngineering()

    def test_cancelled_and_fraud_orders_are_excluded(self):

        # Small sample dataset
        data = pd.DataFrame({
            "order date (DateOrders)": [
                "2017-01-01",
                "2017-01-01",
                "2017-01-01",
                "2017-01-01"
            ],
            "Product Card Id": [1001, 1001, 1001, 1001],
            "Order Item Quantity": [2, 5, 9, 3],
            "Order Status": [
                "COMPLETE",
                "CANCELED",
                "SUSPECTED_FRAUD",
                "PENDING"
            ],
            "Category Name": ["Sports"] * 4,
            "Department Name": ["Fitness"] * 4,
            "Product Price": [100] * 4
        })

        result = self.engineer.create_daily_demand(data)

        # Only COMPLETE and PENDING quantities should remain.
        self.assertEqual(len(result), 1)

        self.assertEqual(
            result["Order Item Quantity"].iloc[0],
            5
        )

    def test_product_wise_chronological_split(self):

        data = []

        # Two products with four dates each.
        for product_id in [1001, 1002]:

            for day in range(1, 5):

                data.append({
                    "Product Card Id": str(product_id),
                    "date": pd.Timestamp(
                        f"2017-01-0{day}"
                    ),
                    "Order Item Quantity": day
                })

        df = pd.DataFrame(data)

        train, test = self.engineer.chronological_split(df)

        # Both products should appear in both datasets.
        self.assertEqual(
            set(train["Product Card Id"]),
            set(test["Product Card Id"])
        )

        # Each product should have three training records
        # and one testing record.
        self.assertEqual(len(train), 6)
        self.assertEqual(len(test), 2)

        # Training dates must precede testing dates.
        train_max = train.groupby(
            "Product Card Id"
        )["date"].max()

        test_min = test.groupby(
            "Product Card Id"
        )["date"].min()

        self.assertTrue(
            (train_max < test_min).all()
        )

    def test_product_history_classification(self):

        train = pd.DataFrame({
            "Product Card Id": (
                ["1001"] * 30
                + ["1002"] * 15
            )
        })

        forecaster = FinalForecaster()

        result = forecaster.classify_products(train)

        classifications = result.set_index(
            "Product Card Id"
        )["Classification"]

        self.assertEqual(
            classifications["1001"],
            "Established"
        )

        self.assertEqual(
            classifications["1002"],
            "Limited history"
        )


if __name__ == "__main__":
    unittest.main()
