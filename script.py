
from src.components.data_ingestion import DataIngestion
from src.components.feature_engineering import FeatureEngineering
from src.components.final_forecasting import FinalForecaster
from src.components.inventory_optimization import InventoryOptimizer


def main():

    print("\n" + "=" * 65)
    print("E-COMMERCE DEMAND FORECASTING")
    print("=" * 65)

    # Step 1: Data ingestion
    print("\n[1/3] Running data ingestion...")

    ingestion = DataIngestion()
    ingestion.initiate_data_ingestion()

    # Step 2: Feature engineering
    print("\n[2/3] Running feature engineering...")

    feature_engineering = FeatureEngineering()
    feature_engineering.initiate_feature_engineering()

    # Step 3: Model tuning and final forecasting
    print("\n[3/3] Running final forecasting...")

    forecaster = FinalForecaster()
    results = forecaster.run()

    # Step 4: Inventory optimization
    print("\n[4/4] Running inventory optimization...")

    inventory_optimizer = InventoryOptimizer()
    inventory_results = inventory_optimizer.run()

    print("\n" + "=" * 65)
    print("FORECASTING PIPELINE COMPLETED")
    print("=" * 65)

    print("\nFINAL EVALUATION RESULTS:\n")
    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nGenerated files:")
    print("- artifacts/model.pkl")
    print("- artifacts/final_forecasting/model_evaluation.csv")
    print("- artifacts/final_forecasting/product_predictions.csv")
    print("- artifacts/inventory/inventory_recommendations.csv")


if __name__ == "__main__":
    main()
