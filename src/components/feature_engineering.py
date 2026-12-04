
import os
import sys

import numpy as np
import pandas as pd

from src.logger import logging
from src.exception import CustomException


class FeatureEngineering:

    def __init__(self):

        self.raw_data_path = os.path.join(
            "artifacts", "raw.csv"
        )

        self.featured_data_path = os.path.join(
            "artifacts", "featured_data.csv"
        )

        self.train_data_path = os.path.join(
            "artifacts", "train_features.csv"
        )

        self.test_data_path = os.path.join(
            "artifacts", "test_features.csv"
        )

        self.date_col = "order date (DateOrders)"
        self.product_col = "Product Card Id"
        self.target_col = "Order Item Quantity"

    # --------------------------------------------------
    # 1. CREATE DAILY PRODUCT-LEVEL DEMAND
    # --------------------------------------------------

    def create_daily_demand(self, df):

        logging.info("Creating daily product-level demand")

        required_cols = [
            self.date_col,
            self.product_col,
            self.target_col,
            "Category Name",
            "Department Name",
            "Product Price"
        ]

        missing_cols = [
            col for col in required_cols
            if col not in df.columns
        ]

        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}"
            )

        df = df[required_cols].copy()

        # Convert dates and numeric values.
        df[self.date_col] = pd.to_datetime(
            df[self.date_col],
            errors="coerce"
        )

        df[self.target_col] = pd.to_numeric(
            df[self.target_col],
            errors="coerce"
        )

        df["Product Price"] = pd.to_numeric(
            df["Product Price"],
            errors="coerce"
        )

        # Validate important fields.
        if df[self.date_col].isna().any():
            raise ValueError(
                "Invalid or missing order dates found."
            )

        if df[self.product_col].isna().any():
            raise ValueError(
                "Missing Product Card Id values found."
            )

        if df[self.target_col].isna().any():
            raise ValueError(
                "Invalid or missing demand values found."
            )

        if df["Product Price"].isna().any():
            raise ValueError(
                "Invalid or missing product prices found."
            )

        if (df[self.target_col] < 0).any():
            raise ValueError(
                "Negative demand values found."
            )

        if (df["Product Price"] < 0).any():
            raise ValueError(
                "Negative product prices found."
            )

        # Normalize timestamps to calendar dates.
        df["date"] = df[self.date_col].dt.normalize()

        # Aggregate transactions into daily product demand.
        daily_df = (
            df.groupby(
                ["date", self.product_col],
                as_index=False
            )
            .agg({
                self.target_col: "sum",
                "Category Name": "first",
                "Department Name": "first",
                "Product Price": "first"
            })
        )

        # Product ID remains an identifier.
        # It will not be used as a model input.
        daily_df[self.product_col] = (
            daily_df[self.product_col].astype(str)
        )

        # Ensure price is numeric.
        daily_df["Product Price"] = pd.to_numeric(
            daily_df["Product Price"],
            errors="raise"
        )

        logging.info(
            f"Daily aggregated records: {len(daily_df)}"
        )

        logging.info(
            f"Unique products: {daily_df[self.product_col].nunique()}"
        )

        return daily_df

    # --------------------------------------------------
    # 2. FILL MISSING PRODUCT CALENDAR DATES
    # --------------------------------------------------

    def fill_missing_product_dates(self, daily_df):

        logging.info("Filling missing product calendar dates")

        product_frames = []

        for product_id, product_df in daily_df.groupby(
            self.product_col
        ):

            product_df = product_df.sort_values("date")

            date_range = pd.date_range(
                start=product_df["date"].min(),
                end=product_df["date"].max(),
                freq="D"
            )

            product_df = (
                product_df
                .set_index("date")
                .reindex(date_range)
            )

            product_df.index.name = "date"

            product_df[self.product_col] = product_id

            # Missing dates represent zero observed demand.
            product_df[self.target_col] = (
                product_df[self.target_col].fillna(0)
            )

            # Restore static product attributes.
            for col in [
                "Category Name",
                "Department Name",
                "Product Price"
            ]:

                product_df[col] = (
                    product_df[col]
                    .ffill()
                    .bfill()
                )

            product_frames.append(
                product_df.reset_index()
            )

        result = pd.concat(
            product_frames,
            ignore_index=True
        )

        result = result.sort_values(
            [self.product_col, "date"]
        ).reset_index(drop=True)

        if result[
            ["Category Name", "Department Name", "Product Price"]
        ].isna().any().any():

            raise ValueError(
                "Missing product attributes after date filling."
            )

        logging.info(
            f"Records after filling missing dates: {len(result)}"
        )

        return result

    # --------------------------------------------------
    # 3. CREATE FORECASTING FEATURES
    # --------------------------------------------------

    def create_forecasting_features(self, df):

        logging.info("Creating forecasting features")

        df = df.sort_values(
            [self.product_col, "date"]
        ).copy()

        # ----------------------------------------------
        # A. CALENDAR FEATURES
        # ----------------------------------------------

        df["day_of_week"] = df["date"].dt.dayofweek

        df["month"] = df["date"].dt.month

        df["day_of_year"] = df["date"].dt.dayofyear

        df["is_weekend"] = (
            df["day_of_week"] >= 5
        ).astype(int)

        # Cyclical yearly features.
        df["day_of_year_sin"] = np.sin(
            2 * np.pi * df["day_of_year"] / 365.25
        )

        df["day_of_year_cos"] = np.cos(
            2 * np.pi * df["day_of_year"] / 365.25
        )

        # ----------------------------------------------
        # B. PRODUCT-SPECIFIC HISTORICAL FEATURES
        # ----------------------------------------------

        grouped_demand = df.groupby(
            self.product_col
        )[self.target_col]

        # Previous demand values.
        df["lag_1"] = grouped_demand.shift(1)

        df["lag_7"] = grouped_demand.shift(7)

        # All rolling features use previous observations.
        previous_demand = grouped_demand.shift(1)

        previous_demand_groups = previous_demand.groupby(
            df[self.product_col]
        )

        # Previous 7-day average.
        df["rolling_mean_7"] = (
            previous_demand_groups
            .rolling(window=7, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

        # Previous 30-day average.
        df["rolling_mean_30"] = (
            previous_demand_groups
            .rolling(window=30, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

        # Previous 30-day demand standard deviation.
        df["rolling_std_30"] = (
            previous_demand_groups
            .rolling(window=30, min_periods=2)
            .std()
            .reset_index(level=0, drop=True)
        )

        # ----------------------------------------------
        # C. INTERMITTENT DEMAND FEATURES
        # ----------------------------------------------

        # 1 indicates a zero-demand day.
        previous_zero_demand = (
            previous_demand == 0
        ).astype(float)

        previous_zero_groups = previous_zero_demand.groupby(
            df[self.product_col]
        )

        # Share of zero-demand days in the previous 30 days.
        df["zero_demand_share_30"] = (
            previous_zero_groups
            .rolling(window=30, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

        # Historical average demand using all previous days.
        df["historical_mean"] = (
            previous_demand
            .groupby(df[self.product_col])
            .expanding(min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

        # ----------------------------------------------
        # D. HISTORY AVAILABILITY FEATURES
        # ----------------------------------------------

        # Number of previous calendar days available.
        df["history_days"] = (
            df.groupby(self.product_col).cumcount()
        )

        # Flag products with at least 30 previous days.
        df["has_30_days_history"] = (
            df["history_days"] >= 30
        ).astype(int)

        # Replace undefined standard deviation.
        # This occurs when fewer than two previous days exist.
        df["rolling_std_30"] = (
            df["rolling_std_30"].fillna(0)
        )

        # Retain early records.
        # Insufficient history is handled later during
        # model training and cold-start evaluation.

        df = df.reset_index(drop=True)

        logging.info(
            f"Records after feature engineering: {len(df)}"
        )

        logging.info(
            f"Records with 30+ days history: "
            f"{df['has_30_days_history'].sum()}"
        )

        logging.info(
            f"Records with less than 30 days history: "
            f"{(df['has_30_days_history'] == 0).sum()}"
        )

        return df

    # --------------------------------------------------
    # 4. GLOBAL CHRONOLOGICAL TRAIN-TEST SPLIT
    # --------------------------------------------------

    def chronological_split(self, df):

        logging.info("Creating chronological train-test split")

        unique_dates = (
            df["date"]
            .drop_duplicates()
            .sort_values()
            .reset_index(drop=True)
        )

        split_index = int(len(unique_dates) * 0.8)

        if split_index == 0 or split_index >= len(unique_dates):
            raise ValueError(
                "Insufficient dates for chronological splitting."
            )

        split_date = unique_dates.iloc[split_index]

        train_df = df[
            df["date"] < split_date
        ].copy()

        test_df = df[
            df["date"] >= split_date
        ].copy()

        if train_df.empty or test_df.empty:
            raise ValueError(
                "Chronological split produced an empty dataset."
            )

        logging.info(f"Split date: {split_date}")

        logging.info(
            f"Training records: {len(train_df)}"
        )

        logging.info(
            f"Testing records: {len(test_df)}"
        )

        logging.info(
            f"Training products: "
            f"{train_df[self.product_col].nunique()}"
        )

        logging.info(
            f"Testing products: "
            f"{test_df[self.product_col].nunique()}"
        )

        return train_df, test_df

    # --------------------------------------------------
    # 5. MAIN FEATURE ENGINEERING PIPELINE
    # --------------------------------------------------

    def initiate_feature_engineering(self):

        try:

            logging.info("Starting feature engineering")

            if not os.path.exists(self.raw_data_path):
                raise FileNotFoundError(
                    f"Raw data not found: {self.raw_data_path}"
                )

            df = pd.read_csv(
                self.raw_data_path,
                encoding="latin1"
            )

            daily_df = self.create_daily_demand(df)

            daily_df = self.fill_missing_product_dates(
                daily_df
            )

            featured_df = self.create_forecasting_features(
                daily_df
            )

            train_df, test_df = self.chronological_split(
                featured_df
            )

            os.makedirs("artifacts", exist_ok=True)

            featured_df.to_csv(
                self.featured_data_path,
                index=False
            )

            train_df.to_csv(
                self.train_data_path,
                index=False
            )

            test_df.to_csv(
                self.test_data_path,
                index=False
            )

            logging.info(
                "Feature engineering completed successfully"
            )

            return train_df, test_df

        except Exception as e:

            logging.error(
                "Feature engineering failed"
            )

            raise CustomException(e, sys)
