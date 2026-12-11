
from flask import Flask, render_template, request
import pandas as pd

from src.components.prediction_pipeline import DemandPredictor


app = Flask(__name__)

# Initialize the predictor once when the application starts.
predictor = DemandPredictor()

# Retrieve available products from historical data.
products = sorted(
    predictor.history["Product Card Id"].unique(),
    key=lambda product: int(product)
)


def calculate_dashboard_metrics():

    history = predictor.history

    product_history = history.groupby("Product Card Id").size()

    total_products = int(product_history.count())
    eligible_products = int((product_history >= 30).sum())

    metrics = {
        "total_products": total_products,
        "eligible_products": eligible_products,
        "limited_history_products": total_products - eligible_products,
        "total_historical_demand": float(
            history["Order Item Quantity"].sum()
        ),
        "average_daily_demand": float(
            history["Order Item Quantity"].mean()
        ),
        "categories": int(history["Category Name"].nunique()),
        "departments": int(history["Department Name"].nunique()),
        "date_start": str(history["date"].min().date()),
        "date_end": str(history["date"].max().date())
    }

    return metrics


# Calculate overview metrics once when the application starts.
dashboard_metrics = calculate_dashboard_metrics()


def calculate_top_products():

    history = predictor.history

    top_products = (
        history.groupby("Product Card Id")["Order Item Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    chart_data = {
        "product_ids": [
            str(int(product_id))
            for product_id in top_products.index
        ],
        "total_demand": [
            float(demand)
            for demand in top_products.values
        ]
    }

    return chart_data


# Calculate top 10 products once when the application starts.
top_products_chart_data = calculate_top_products()


def calculate_product_insights(product_id):

    history = predictor.history

    product_data = history[
        history["Product Card Id"].astype(str) == str(product_id)
    ].copy()

    if product_data.empty:
        return None

    product_data["date"] = pd.to_datetime(product_data["date"])
    product_data = product_data.sort_values("date")

    demand = product_data["Order Item Quantity"]

    # Keep the latest 180 observations for a readable chart.
    chart_history = product_data.tail(180).copy()

    # Convert chart values to JSON-safe Python values.
    def safe_values(column):
        return [
            None if pd.isna(value) else float(value)
            for value in chart_history[column]
        ]

    chart_data = {
        "dates": chart_history["date"].dt.strftime("%Y-%m-%d").tolist(),
        "daily_demand": safe_values("Order Item Quantity"),
        "rolling_7": safe_values("rolling_mean_7"),
        "rolling_30": safe_values("rolling_mean_30")
    }

    insights = {
        "product_id": str(product_id),
        "category": product_data["Category Name"].iloc[0],
        "department": product_data["Department Name"].iloc[0],
        "price": float(product_data["Product Price"].iloc[0]),
        "total_demand": float(demand.sum()),
        "average_daily_demand": float(demand.mean()),
        "demand_std": float(demand.std()) if len(demand) > 1 else 0.0,
        "zero_demand_percentage": float((demand == 0).mean() * 100),
        "history_days": int(len(product_data)),
        "start_date": str(product_data["date"].min().date()),
        "end_date": str(product_data["date"].max().date()),
        "chart_data": chart_data
    }

    return insights



@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    selected_product = ""
    selected_date = ""

    selected_insight_product = request.args.get(
        "insight_product",
        "365"
    )

    if selected_insight_product not in [str(p) for p in products]:
        selected_insight_product = str(products[0])

    product_insights = calculate_product_insights(
        selected_insight_product
    )

    if request.method == "POST":

        selected_product = request.form.get("product_id", "")
        selected_date = request.form.get("forecast_date", "")

        try:

            if not selected_product or not selected_date:
                raise ValueError(
                    "Please select a product and forecast date."
                )

            prediction = predictor.predict(
                selected_product,
                selected_date
            )

        except (ValueError, TypeError) as e:

            error = str(e)

    return render_template(
        "index.html",
        products=products,
        prediction=prediction,
        error=error,
        selected_product=selected_product,
        selected_date=selected_date,
        dashboard_metrics=dashboard_metrics,
        selected_insight_product=selected_insight_product,
        product_insights=product_insights,
        top_products_chart_data=top_products_chart_data
    )


if __name__ == "__main__":

    app.run(debug=True)
