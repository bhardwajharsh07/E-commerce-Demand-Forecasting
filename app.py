from flask import Flask, render_template, request
import pandas as pd
from src.components.prediction_pipeline import DemandPredictor

app = Flask(__name__)
predictor = DemandPredictor()
history = predictor.history
products = sorted(history['Product Card Id'].astype(str).unique(), key=int)


def dashboard_metrics():
    counts = history.groupby('Product Card Id').size()
    eligible = int((counts >= 30).sum())
    return {
        'total_products': int(counts.size), 'eligible_products': eligible,
        'limited_history_products': int(counts.size - eligible),
        'total_historical_demand': float(history['Order Item Quantity'].sum()),
        'average_daily_demand': float(history['Order Item Quantity'].mean()),
        'categories': int(history['Category Name'].nunique()),
        'departments': int(history['Department Name'].nunique()),
        'date_start': str(history['date'].min().date()),
        'date_end': str(history['date'].max().date())
    }


def product_last_dates():
    dates = history.groupby('Product Card Id')['date'].max()
    return {str(int(pid)): (pd.to_datetime(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            for pid, date in dates.items()}


def top_products():
    s = history.groupby('Product Card Id')['Order Item Quantity'].sum().nlargest(10)
    return {'product_ids': [str(int(x)) for x in s.index], 'total_demand': [float(x) for x in s.values]}


def product_insights(product_id):
    d = history[history['Product Card Id'].astype(str) == str(product_id)].copy()
    if d.empty:
        return None
    d['date'] = pd.to_datetime(d['date'])
    d = d.sort_values('date')
    demand = d['Order Item Quantity']
    c = d.tail(180)
    safe = lambda col: [None if pd.isna(x) else float(x) for x in c[col]]
    return {
        'product_id': str(product_id), 'category': str(d['Category Name'].iloc[0]),
        'department': str(d['Department Name'].iloc[0]), 'price': float(d['Product Price'].iloc[0]),
        'total_demand': float(demand.sum()), 'average_daily_demand': float(demand.mean()),
        'demand_std': float(demand.std()) if len(demand) > 1 else 0.0,
        'zero_demand_percentage': float((demand == 0).mean() * 100),
        'history_days': int(len(d)), 'start_date': str(d.date.min().date()), 'end_date': str(d.date.max().date()),
        'chart_data': {'dates': c.date.dt.strftime('%Y-%m-%d').tolist(), 'daily_demand': safe('Order Item Quantity'),
                       'rolling_7': safe('rolling_mean_7'), 'rolling_30': safe('rolling_mean_30')}
    }


def demand_analysis():
    g = history.groupby('Product Card Id')['Order Item Quantity'].agg(
        average='mean', std='std', total='sum', zero_share=lambda s: (s == 0).mean() * 100
    ).reset_index().fillna(0)
    return {'highest': g.nlargest(10, 'average').to_dict('records'),
            'lowest': g.nsmallest(10, 'average').to_dict('records'),
            'variability': g.nlargest(10, 'std').to_dict('records'),
            'labels': [str(int(x)) for x in g['Product Card Id']],
            'averages': [float(x) for x in g['average']],
            'stds': [float(x) for x in g['std']]}


def inventory_rows():
    for path in ('artifacts/inventory/inventory_recommendations.csv', 'artifacts/inventory_recommendations.csv'):
        try:
            return pd.read_csv(path).to_dict('records')
        except FileNotFoundError:
            pass
    return []


METRICS = dashboard_metrics()
TOP = top_products()
PRODUCT_DATES = product_last_dates()


@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        return render_forecast()
    return render_template('overview.html', metrics=METRICS, top=TOP)


@app.route('/analytics')
def analytics():
    selected = request.args.get('product_id', '365')
    if selected not in products:
        selected = products[0] if products else ''
    return render_template('analytics.html', products=products, selected=selected,
                           insight=product_insights(selected) if selected else None)


def render_forecast():
    result = error = None
    selected_product = request.form.get('product_id', '')
    selected_date = request.form.get('forecast_date', '')
    try:
        if not selected_product:
            raise ValueError('Please select a product and forecast date.')
        # The date is determined from the selected product's latest historical record.
        # A supplied date is retained only for backward-compatible validation/tests.
        if not selected_date:
            selected_date = PRODUCT_DATES.get(str(selected_product), '')
        if not selected_date:
            raise ValueError('Please select a product and forecast date.')
        result = predictor.predict(selected_product, selected_date)
    except (ValueError, TypeError) as exc:
        error = str(exc)
    return render_template('forecast.html', products=products, result=result, error=error,
                           selected_product=selected_product, selected_date=selected_date,
                           product_dates=PRODUCT_DATES)


@app.route('/forecast', methods=['GET', 'POST'])
def forecast():
    if request.method == 'POST':
        return render_forecast()
    return render_template('forecast.html', products=products, result=None, error=None,
                           selected_product='', selected_date='', product_dates=PRODUCT_DATES)


@app.route('/inventory')
def inventory():
    return render_template('inventory.html', rows=inventory_rows())


@app.route('/demand-analysis')
def analysis_page():
    return render_template('demand_analysis.html', analysis=demand_analysis())


if __name__ == '__main__':
    app.run(debug=True)
