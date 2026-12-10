
import unittest

from app import app


class TestFlaskApp(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    def test_home_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"E-Commerce Demand Forecasting", response.data)

    def test_valid_prediction(self):
        response = self.client.post(
            "/",
            data={
                "product_id": "19",
                "forecast_date": "2017-09-11"
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Predicted Daily Demand", response.data)
        self.assertIn(b"0.66", response.data)

    def test_invalid_forecast_date(self):
        response = self.client.post(
            "/",
            data={
                "product_id": "19",
                "forecast_date": "2017-09-12"
            }
        )

        self.assertIn(b"Prediction Error", response.data)
        self.assertIn(b"Forecast date must be", response.data)

    def test_empty_inputs(self):
        response = self.client.post(
            "/",
            data={
                "product_id": "",
                "forecast_date": ""
            }
        )

        self.assertIn(b"Please select a product and forecast date.", response.data)

    def test_unknown_product(self):
        response = self.client.post(
            "/",
            data={
                "product_id": "9999",
                "forecast_date": "2017-09-11"
            }
        )

        self.assertIn(b"Product 9999 was not found.", response.data)

    def test_insufficient_history(self):
        response = self.client.post(
            "/",
            data={
                "product_id": "60",
                "forecast_date": "2017-10-03"
            }
        )

        self.assertIn(
            b"At least 30 days of product history are required.",
            response.data
        )


if __name__ == "__main__":
    unittest.main()
