
from flask import Flask, render_template, request

from src.components.prediction_pipeline import DemandPredictor


app = Flask(__name__)

# Initialize the predictor once when the application starts.
predictor = DemandPredictor()

# Retrieve available products from historical data.
products = sorted(
    predictor.history["Product Card Id"].unique(),
    key=lambda product: int(product)
)


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    selected_product = ""
    selected_date = ""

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
        selected_date=selected_date
    )


if __name__ == "__main__":

    app.run(debug=True)
