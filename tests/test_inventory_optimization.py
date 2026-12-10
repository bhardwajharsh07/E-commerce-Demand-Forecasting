
import os
import tempfile
import unittest

import pandas as pd

from src.components.inventory_optimization import InventoryOptimizer


class TestInventoryOptimization(unittest.TestCase):

    def test_inventory_calculations(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            # Create sample training data.
            dates = pd.date_range(
                start="2020-01-01",
                periods=30,
                freq="D"
            )

            sample_data = pd.DataFrame({

                "Product Card Id": ["1001"] * 30,

                "date": dates,

                "Order Item Quantity": [10] * 30,

                "Category Name": ["Sports"] * 30,

                "Department Name": ["Fitness"] * 30,

                "Product Price": [100] * 30

            })

            input_path = os.path.join(
                temp_dir,
                "train_features.csv"
            )

            sample_data.to_csv(
                input_path,
                index=False
            )

            # Configure optimizer to use temporary files.
            optimizer = InventoryOptimizer()

            optimizer.train_path = input_path

            optimizer.output_dir = os.path.join(
                temp_dir,
                "inventory"
            )

            optimizer.output_path = os.path.join(
                optimizer.output_dir,
                "inventory_recommendations.csv"
            )

            result = optimizer.run()

            # Verify product count.
            self.assertEqual(len(result), 1)

            # Constant demand means standard deviation is zero.
            self.assertEqual(
                result["Average Daily Demand"].iloc[0],
                10
            )

            self.assertEqual(
                result["Safety Stock"].iloc[0],
                0
            )

            # Reorder point = 10 * 7 + 0 = 70.
            self.assertEqual(
                result["Reorder Point"].iloc[0],
                70
            )

            # Stock target = 10 * (7 + 7) + 0 = 140.
            self.assertEqual(
                result["Recommended Stock Target"].iloc[0],
                140
            )

            # Verify output CSV was created.
            self.assertTrue(
                os.path.exists(optimizer.output_path)
            )

    def test_missing_required_column(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            sample_data = pd.DataFrame({
                "Product Card Id": ["1001"],
                "date": ["2020-01-01"]
            })

            input_path = os.path.join(
                temp_dir,
                "train_features.csv"
            )

            sample_data.to_csv(
                input_path,
                index=False
            )

            optimizer = InventoryOptimizer()

            optimizer.train_path = input_path

            with self.assertRaises(ValueError):
                optimizer.run()


if __name__ == "__main__":
    unittest.main()
