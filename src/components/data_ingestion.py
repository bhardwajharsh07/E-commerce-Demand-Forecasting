
import os
import sys
import pandas as pd

from src.logger import logging
from src.exception import CustomException


class DataIngestion:

    def __init__(self):
        self.source_data_path = os.path.join(
            "data", "raw", "DataCoSupplyChainDataset.csv"
        )
        self.raw_data_path = os.path.join("artifacts", "raw.csv")

    def initiate_data_ingestion(self):
        try:
            logging.info("Starting data ingestion")

            # Load the original dataset.
            df = pd.read_csv(
                self.source_data_path,
                encoding="latin1"
            )

            if df.empty:
                raise ValueError("The source dataset is empty.")

            logging.info(
                f"Loaded {df.shape[0]} rows and {df.shape[1]} columns"
            )

            # Identify and convert date columns.
            date_cols = [
                col for col in df.columns
                if "date" in col.lower()
            ]

            for col in date_cols:
                df[col] = pd.to_datetime(
                    df[col],
                    errors="coerce"
                )

            # Validate the order date column.
            order_date_col = "order date (DateOrders)"

            if order_date_col not in df.columns:
                raise ValueError(
                    f"Required column '{order_date_col}' not found."
                )

            if df[order_date_col].isna().any():
                raise ValueError(
                    "Order dates contain missing or invalid values. "
                    "Inspect these records before proceeding."
                )

            # Sort transactions chronologically.
            df = df.sort_values(
                order_date_col
            ).reset_index(drop=True)

            # Save the processed raw dataset.
            os.makedirs("artifacts", exist_ok=True)

            df.to_csv(
                self.raw_data_path,
                index=False
            )

            logging.info(
                f"Saved processed raw data to {self.raw_data_path}"
            )
            logging.info("Data ingestion completed successfully")

            return self.raw_data_path

        except Exception as e:
            logging.error("Data ingestion failed")
            raise CustomException(e, sys)
