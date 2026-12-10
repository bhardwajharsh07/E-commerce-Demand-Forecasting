
import os

import joblib
import numpy as np
import pandas as pd


class DemandPredictor:

    
    def __init__(self):

        self.model_path = "artifacts/model.pkl"
        self.history_path = "artifacts/featured_data.csv"

        self.product = "Product Card Id"
        self.target = "Order Item Quantity"

        self.categorical_features = [
            "Category Name",
            "Department Name"
        ]

        self.numerical_features = [
            "Product Price",
            "day_of_week",
            "month",
            "day_of_year",
            "is_weekend",
            "day_of_year_sin",
            "day_of_year_cos",
            "lag_1",
            "lag_7",
            "rolling_mean_7",
            "rolling_mean_30",
            "rolling_std_30",
            "zero_demand_share_30",
            "historical_mean",
            "history_days"
        ]

        self.feature_columns = (
            self.categorical_features
            + self.numerical_features
        )

        # Load resources once when the object is created.
        self.model, self.history = self.load_resources()


    # --------------------------------------------------
    # 1. LOAD MODEL AND HISTORICAL DATA
    # --------------------------------------------------

    def load_resources(self):

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        if not os.path.exists(self.history_path):
            raise FileNotFoundError(
                f"Historical data not found: {self.history_path}"
            )

        model = joblib.load(self.model_path)

        history = pd.read_csv(self.history_path)

        required_columns = [
            self.product,
            "date",
            self.target,
            "Category Name",
            "Department Name",
            "Product Price"
        ]

        missing = [
            col for col in required_columns
            if col not in history.columns
        ]

        if missing:
            raise ValueError(
                f"Missing historical columns: {missing}"
            )

        history["date"] = pd.to_datetime(
            history["date"],
            errors="coerce"
        )

        history[self.product] = (
            history[self.product].astype(str)
        )

        history[self.target] = pd.to_numeric(
            history[self.target],
            errors="coerce"
        )

        if history[required_columns].isna().any().any():
            raise ValueError(
                "Historical data contains missing or invalid values."
            )

        if (history[self.target] < 0).any():
            raise ValueError(
                "Negative historical demand values found."
            )

        return model, history

    # --------------------------------------------------
    # 2. PREPARE FEATURES FOR ONE PRODUCT
    # --------------------------------------------------

    def prepare_features(
        self,
        history,
        product_id,
        forecast_date
    ):

        product_id = str(product_id)

        forecast_date = pd.to_datetime(
            forecast_date,
            errors="raise"
        ).normalize()

        product_history = history[
            history[self.product] == product_id
        ].sort_values("date").copy()

        if product_history.empty:
            raise ValueError(
                f"Product {product_id} was not found."
            )

        if product_history["date"].duplicated().any():
            raise ValueError(
                "Duplicate dates found for this product."
            )

        last_date = product_history["date"].max()

        expected_date = last_date + pd.Timedelta(days=1)

        if forecast_date != expected_date:
            raise ValueError(
                f"Forecast date must be {expected_date.date()} "
                "for a one-day-ahead prediction."
            )

        demand = product_history[
            self.target
        ].astype(float)

        if len(demand) < 30:
            raise ValueError(
                "At least 30 days of product history are required."
            )

        # Product attributes
        latest = product_history.iloc[-1]

        # Calendar features
        day_of_week = forecast_date.dayofweek
        day_of_year = forecast_date.dayofyear

        # Historical demand features
        last_30 = demand.tail(30)

        features = {

            "Category Name": str(latest["Category Name"]),

            "Department Name": str(latest["Department Name"]),

            "Product Price": float(latest["Product Price"]),

            "day_of_week": day_of_week,

            "month": forecast_date.month,

            "day_of_year": day_of_year,

            "is_weekend": int(day_of_week >= 5),

            "day_of_year_sin": np.sin(
                2 * np.pi * day_of_year / 365.25
            ),

            "day_of_year_cos": np.cos(
                2 * np.pi * day_of_year / 365.25
            ),

            "lag_1": float(demand.iloc[-1]),

            "lag_7": float(demand.iloc[-7]),

            "rolling_mean_7": float(
                demand.tail(7).mean()
            ),

            "rolling_mean_30": float(
                last_30.mean()
            ),

            "rolling_std_30": float(
                last_30.std(ddof=1)
            ),

            "zero_demand_share_30": float(
                (last_30 == 0).mean()
            ),

            "historical_mean": float(
                demand.mean()
            ),

            "history_days": len(demand)
        }

        return pd.DataFrame(
            [features],
            columns=self.feature_columns
        )

    # --------------------------------------------------
    # 3. GENERATE DEMAND PREDICTION
    # --------------------------------------------------

    
    def predict(self, product_id, forecast_date):

        features = self.prepare_features(
            self.history,
            product_id,
            forecast_date
        )

        prediction = self.model.predict(features)[0]

        prediction = max(float(prediction), 0)

        return {
            "Product Card Id": str(product_id),
            "Forecast Date": str(
                pd.to_datetime(forecast_date).date()
            ),
            "Predicted Daily Demand": round(
                prediction, 2
            )
        }
