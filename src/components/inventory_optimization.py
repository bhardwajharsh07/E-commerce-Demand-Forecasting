
import os
import math

import numpy as np
import pandas as pd


class InventoryOptimizer:

    def __init__(self):

        self.train_path = "artifacts/train_features.csv"

        self.output_dir = "artifacts/inventory"
        self.output_path = os.path.join(
            self.output_dir,
            "inventory_recommendations.csv"
        )

        # Planning assumptions
        self.lead_time = 7
        self.review_period = 7
        self.service_level = 0.95
        self.z_score = 1.645

        self.history_window = 30

        self.product = "Product Card Id"
        self.target = "Order Item Quantity"

    # --------------------------------------------------
    # INVENTORY OPTIMIZATION
    # --------------------------------------------------

    def run(self):

        print("\nStarting inventory optimization...")

        if not os.path.exists(self.train_path):
            raise FileNotFoundError(
                f"Training data not found: {self.train_path}"
            )

        df = pd.read_csv(self.train_path)

        required_columns = [
            self.product,
            "date",
            self.target,
            "Category Name",
            "Department Name",
            "Product Price"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        df["date"] = pd.to_datetime(df["date"])

        df[self.product] = df[self.product].astype(str)

        df[self.target] = pd.to_numeric(
            df[self.target],
            errors="coerce"
        )

        if df[self.target].isna().any():
            raise ValueError("Missing or invalid demand values.")

        if (df[self.target] < 0).any():
            raise ValueError("Negative demand values found.")

        recommendations = []

        for product_id, product_df in df.groupby(self.product):

            product_df = product_df.sort_values("date")

            # Use only the latest 30 training observations.
            recent = product_df.tail(self.history_window)

            daily_demand = recent[self.target]

            average_demand = daily_demand.mean()

            demand_std = daily_demand.std(ddof=1)

            if pd.isna(demand_std):
                demand_std = 0

            # Safety stock protects against demand variation.
            safety_stock = math.ceil(
                self.z_score
                * demand_std
                * np.sqrt(self.lead_time)
            )

            # Reorder point = lead-time demand + safety stock.
            reorder_point = math.ceil(
                average_demand * self.lead_time
                + safety_stock
            )

            # Target stock covers lead time and review period.
            stock_target = math.ceil(
                average_demand
                * (self.lead_time + self.review_period)
                + safety_stock
            )

            recommendations.append({

                "Product Card Id": product_id,

                "Category Name": product_df[
                    "Category Name"
                ].iloc[0],

                "Department Name": product_df[
                    "Department Name"
                ].iloc[0],

                "Product Price": product_df[
                    "Product Price"
                ].iloc[0],

                "Demand Observations": len(recent),

                "Average Daily Demand": round(
                    average_demand, 2
                ),

                "Daily Demand Std": round(
                    demand_std, 2
                ),

                "Safety Stock": safety_stock,

                "Reorder Point": reorder_point,

                "Recommended Stock Target": stock_target,

                "Lead Time Days": self.lead_time,

                "Review Period Days": self.review_period,

                "Service Level": self.service_level

            })

        result = pd.DataFrame(recommendations)

        os.makedirs(self.output_dir, exist_ok=True)

        result.to_csv(
            self.output_path,
            index=False
        )

        print("\nINVENTORY OPTIMIZATION COMPLETED")

        print("Products processed:", len(result))

        print("\nSample recommendations:")

        print(result.head(10).to_string(index=False))

        print("\nSaved inventory recommendations:")
        print(self.output_path)

        return result
