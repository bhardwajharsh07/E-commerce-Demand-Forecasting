
import os
import warnings

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error


class FinalForecaster:

    def __init__(self):

        self.train_path = "artifacts/train_features.csv"
        self.test_path = "artifacts/test_features.csv"

        self.output_dir = "artifacts/final_forecasting"

        self.target = "Order Item Quantity"
        self.product = "Product Card Id"
        self.history = "has_30_days_history"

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
            self.categorical_features +
            self.numerical_features
        )

    # --------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------

    def load_data(self):

        train = pd.read_csv(self.train_path)
        test = pd.read_csv(self.test_path)

        for df in [train, test]:

            df["date"] = pd.to_datetime(df["date"])

            df[self.product] = df[self.product].astype(str)

            for col in self.categorical_features:
                df[col] = df[col].fillna("Unknown").astype(str)

            for col in self.numerical_features + [self.target]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Validate chronological separation independently
        # for every product.

        train_max_dates = (
            train.groupby(self.product)["date"].max()
        )

        test_min_dates = (
            test.groupby(self.product)["date"].min()
        )

        if set(train_max_dates.index) != set(test_min_dates.index):
            raise ValueError(
                "Training and testing do not contain the same products."
            )

        if not (train_max_dates < test_min_dates).all():
            raise ValueError(
                "Training and test dates overlap for one or more products."
            )

        if train[self.target].isna().any():
            raise ValueError("Training target contains missing values.")

        if test[self.target].isna().any():
            raise ValueError("Test target contains missing values.")

        train_mature = train[
            train[self.history] == 1
        ].copy()

        test_mature = test[
            test[self.history] == 1
        ].copy()

        if train_mature[self.feature_columns].isna().any().any():
            raise ValueError("Missing features in mature training records.")

        if test_mature[self.feature_columns].isna().any().any():
            raise ValueError("Missing features in mature test records.")

        return train, test, train_mature, test_mature


    # --------------------------------------------------
    # 2. PRODUCT HISTORY CLASSIFICATION
    # --------------------------------------------------

    def classify_products(self, train):

        product_history = (
            train.groupby(self.product)
            .size()
            .reset_index(name="training_days")
        )

        product_history["Classification"] = np.select(
            [
                product_history["training_days"] >= 30,
                product_history["training_days"] < 30
            ],
            [
                "Established",
                "Limited history"
            ],
            default="Unseen"
        )

        print("\nPRODUCT HISTORY CLASSIFICATION")
        print(
            product_history["Classification"]
            .value_counts()
            .to_string()
        )

        return product_history

    # --------------------------------------------------
    # 3. LIGHTGBM
    # --------------------------------------------------

    def create_lightgbm_pipeline(self):

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    self.categorical_features
                ),
                (
                    "numerical",
                    "passthrough",
                    self.numerical_features
                )
            ]
        )

        model = LGBMRegressor(
            objective="regression",
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        )

        return Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    # --------------------------------------------------
    # 4. LIGHTGBM HYPERPARAMETER TUNING
    # --------------------------------------------------

    def tune_lightgbm(self, train_mature):

        print("\nStarting LightGBM hyperparameter tuning...")

        # Sort records chronologically.
        train_mature = train_mature.sort_values("date").copy()

        # Create expanding-window validation splits using dates.
        unique_dates = (
            train_mature["date"]
            .drop_duplicates()
            .sort_values()
            .to_numpy()
        )

        initial_size = int(len(unique_dates) * 0.5)
        remaining_dates = unique_dates[initial_size:]

        validation_windows = np.array_split(remaining_dates, 3)

        cv_splits = []

        for window in validation_windows:

            validation_start = pd.Timestamp(window[0])

            fit_indices = np.where(
                train_mature["date"].to_numpy() < validation_start
            )[0]

            validation_indices = np.where(
                train_mature["date"].isin(window)
            )[0]

            cv_splits.append((fit_indices, validation_indices))

        X = train_mature[self.feature_columns]
        y = train_mature[self.target]

        pipeline = self.create_lightgbm_pipeline()

        param_grid = {
            "model__n_estimators": [300, 500],
            "model__num_leaves": [15, 31]
        }

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=cv_splits,
            n_jobs=1,
            verbose=1
        )

        search.fit(X, y)

        print("\nBest LightGBM parameters:")
        print(search.best_params_)

        print(
            "Best cross-validation MAE:",
            round(-search.best_score_, 4)
        )

        return search.best_estimator_, search.best_params_, -search.best_score_

    # --------------------------------------------------
    # 5. METRICS
    # --------------------------------------------------

    def calculate_metrics(self, actual, predicted):

        actual = np.asarray(actual, dtype=float)
        predicted = np.maximum(
            np.asarray(predicted, dtype=float),
            0
        )

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        total_actual = np.sum(np.abs(actual))

        wape = (
            np.sum(np.abs(actual - predicted))
            / total_actual * 100
            if total_actual > 0 else np.nan
        )

        return mae, rmse, wape

    def add_result(self, results, df, predictions, model, population):

        mae, rmse, wape = self.calculate_metrics(
            df[self.target],
            predictions
        )

        results.append({
            "Model": model,
            "Population": population,
            "Records": len(df),
            "Products": df[self.product].nunique(),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "WAPE (%)": round(wape, 2)
        })

    # --------------------------------------------------
    # 6. SARIMA ROLLING ONE-STEP FORECAST
    # --------------------------------------------------

    def sarima_predictions(self, train, test):

        predictions = {}
        failed_products = []

        warm_products = set(train[self.product])

        print("\nRunning SARIMA for known products...")

        for position, product_id in enumerate(
            sorted(warm_products),
            start=1
        ):

            product_train = train[
                train[self.product] == product_id
            ].sort_values("date")

            product_test = test[
                test[self.product] == product_id
            ].sort_values("date")

            if product_test.empty:
                continue

            history = product_train[self.target].to_numpy(
                dtype=float
            )

            if len(history) < 60:
                failed_products.append(product_id)
                continue

            try:

                with warnings.catch_warnings():

                    warnings.simplefilter("ignore")

                    model = SARIMAX(
                        history,
                        order=(1, 0, 1),
                        seasonal_order=(1, 0, 1, 7),
                        enforce_stationarity=False,
                        enforce_invertibility=False
                    )

                    fitted = model.fit(
                        disp=False,
                        maxiter=50
                    )

                    for _, row in product_test.iterrows():

                        forecast = fitted.get_forecast(
                            steps=1
                        ).predicted_mean

                        prediction = max(
                            float(np.asarray(forecast).reshape(-1)[0]),
                            0
                        )

                        predictions[row.name] = prediction

                        # Actual demand becomes available after
                        # the one-day-ahead prediction.
                        fitted = fitted.append(
                            [float(row[self.target])],
                            refit=False
                        )

            except Exception as error:

                print(
                    f"SARIMA failed for product {product_id}: {error}"
                )

                failed_products.append(product_id)

            if position % 10 == 0:
                print(
                    f"Processed {position}/{len(warm_products)} products"
                )

        print(
            "\nSARIMA failed or skipped products:",
            len(set(failed_products))
        )

        return predictions, sorted(set(failed_products))

    # --------------------------------------------------
    # 7. EVALUATION
    # --------------------------------------------------

    def run(self):

        os.makedirs(self.output_dir, exist_ok=True)

        print("Loading datasets...")

        train, test, train_mature, test_mature = (
            self.load_data()
        )
        product_classification = self.classify_products(train)

        print("Mature training records:", len(train_mature))
        print("Mature test records:", len(test_mature))

        trained_products = set(train_mature[self.product])

        test_mature["Group"] = np.where(
            test_mature[self.product].isin(trained_products),
            "Warm-start",
            "New-to-model"
        )

        warm = test_mature[
            test_mature["Group"] == "Warm-start"
        ].copy()

        new = test_mature[
            test_mature["Group"] == "New-to-model"
        ].copy()

        print("\nWarm-start records:", len(warm))
        print("New-to-model records:", len(new))

        # ----------------------------------------------
        # TUNE AND TRAIN LIGHTGBM
        # ----------------------------------------------

        print("\nTuning and training LightGBM...")

        lightgbm, best_params, best_cv_mae = self.tune_lightgbm(
            train_mature
        )

        # Save the tuned model at the Unit 5 checkpoint location.
        os.makedirs("artifacts", exist_ok=True)

        joblib.dump(
            lightgbm,
            "artifacts/model.pkl"
        )

        print("\nTuned LightGBM model saved.")
        print("Best parameters:", best_params)
        print("Best CV MAE:", round(best_cv_mae, 4))

        lgb_predictions = np.maximum(
            lightgbm.predict(
                test_mature[self.feature_columns]
            ),
            0
        )

        test_mature["LightGBM"] = lgb_predictions

        # ----------------------------------------------
        # PERSISTENCE
        # ----------------------------------------------

        test_mature["Persistence"] = np.maximum(
            test_mature["lag_1"].to_numpy(dtype=float),
            0
        )

        # ----------------------------------------------
        # SARIMA
        # ----------------------------------------------

        sarima_map, failed_products = self.sarima_predictions(
            train,
            test_mature
        )

        test_mature["SARIMA"] = test_mature.index.map(
            sarima_map
        )

        # Recreate populations AFTER adding prediction columns.
        warm = test_mature[
            test_mature["Group"] == "Warm-start"
        ].copy()

        new = test_mature[
            test_mature["Group"] == "New-to-model"
        ].copy()

        # ----------------------------------------------
        # RESULTS
        # ----------------------------------------------

        results = []

        populations = [
            ("All mature products", test_mature),
            ("Warm-start", warm),
            ("New-to-model", new)
        ]

        for population_name, population in populations:

            if population.empty:
                continue

            # LightGBM: all eligible records
            self.add_result(
                results,
                population,
                population["LightGBM"].to_numpy(),
                "LightGBM",
                population_name
            )

            # Persistence: all eligible records
            self.add_result(
                results,
                population,
                population["Persistence"].to_numpy(),
                "Persistence",
                population_name
            )

            # SARIMA: only records with actual SARIMA predictions
            sarima_valid = population[
                population["SARIMA"].notna()
            ].copy()

            if not sarima_valid.empty:

                self.add_result(
                    results,
                    sarima_valid,
                    sarima_valid["SARIMA"].to_numpy(),
                    "SARIMA",
                    population_name + " (SARIMA eligible)"
                )

        # ----------------------------------------------
        # HYBRID STRATEGY
        # ----------------------------------------------

        # Use SARIMA for products with valid SARIMA forecasts.
        # Otherwise, use persistence.

        test_mature["Hybrid"] = test_mature["SARIMA"].fillna(
            test_mature["Persistence"]
        )

        self.add_result(
            results,
            test_mature,
            test_mature["Hybrid"].to_numpy(),
            "Hybrid (SARIMA + Persistence fallback)",
            "All mature products"
        )

        results_df = pd.DataFrame(results)

        predictions_path = os.path.join(
            self.output_dir,
            "product_predictions.csv"
        )

        evaluation_path = os.path.join(
            self.output_dir,
            "model_evaluation.csv"
        )

        test_mature.to_csv(
            predictions_path,
            index=False
        )

        results_df.to_csv(
            evaluation_path,
            index=False
        )

        print("\nFINAL FORECASTING EVALUATION")
        print(results_df.to_string(index=False))

        print("\nFailed/skipped SARIMA products:", failed_products)

        print("\nSaved evaluation:", evaluation_path)
        print("Saved predictions:", predictions_path)

        return results_df


if __name__ == "__main__":

    forecaster = FinalForecaster()
    forecaster.run()
