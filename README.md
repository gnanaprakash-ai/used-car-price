# Used Car Price Prediction API

A Python backend that predicts a used car's price from its details
(brand, model, year, mileage, fuel type, transmission, owner count,
engine size) using a Random Forest regression model trained with
scikit-learn, served over a Flask REST API.

## Project structure

```
used-car-price-api/
├── data/
│   └── used_cars.csv        # training dataset
├── model/
│   └── price_model.joblib   # trained model (created by train_model.py)
├── generate_dataset.py      # creates a synthetic sample dataset
├── train_model.py           # trains and saves the model
├── app.py                   # Flask API that serves predictions
└── requirements.txt
```

## 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get a dataset

Use the included synthetic dataset generator, or drop in your own real
data at `data/used_cars.csv` — just keep these exact column names:

| column        | type    | example  |
|---------------|---------|----------|
| brand         | text    | Toyota   |
| model         | text    | Corolla  |
| year          | int     | 2019     |
| mileage       | float   | 45000    |
| fuel_type     | text    | Petrol / Diesel / Electric / Hybrid |
| transmission  | text    | Manual / Automatic |
| owner_count   | int     | 1        |
| engine_size   | float   | 1.8      |
| price         | float   | 18500    | ← target column, training data only

To generate the sample dataset:

```bash
python3 generate_dataset.py
```

## 3. Train the model

```bash
python3 train_model.py
```

This prints held-out test metrics (MAE, MAPE, R²) and saves the fitted
pipeline to `model/price_model.joblib`. Re-run this any time you update
the dataset.

## 4. Run the API

```bash
python3 app.py
```

Server starts at `http://localhost:5000`.

### Endpoints

**`GET /health`** — liveness check.

**`GET /metadata`** — returns known brands/models, valid category
values, and the model's training metrics (handy for populating a
frontend dropdown).

**`POST /predict`** — predicts a price.

Request body:
```json
{
  "brand": "Toyota",
  "model": "Corolla",
  "year": 2019,
  "mileage": 45000,
  "fuel_type": "Petrol",
  "transmission": "Manual",
  "owner_count": 1,
  "engine_size": 1.8
}
```

Response:
```json
{
  "predicted_price": 20710.6,
  "price_range_80pct": { "low": 16597.92, "high": 23474.67 },
  "input": { ... }
}
```

`price_range_80pct` comes from the spread of predictions across the
forest's individual trees — a rough 80% confidence band, not a formal
prediction interval.

### Example curl

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"brand":"Toyota","model":"Corolla","year":2019,"mileage":45000,
       "fuel_type":"Petrol","transmission":"Manual","owner_count":1,
       "engine_size":1.8}'
```

## Notes

- The included dataset is **synthetic** (formula + random noise), meant
  to demonstrate the full pipeline end-to-end. Swap in real listings
  data for real predictions — the more rows and the more representative
  they are of your market, the better.
- CORS is enabled for all origins in `app.py` so a separate frontend
  (e.g. the HTML predictor page) can call this API directly from the
  browser. Restrict `Access-Control-Allow-Origin` before deploying
  publicly.
- For production, run behind a proper WSGI server (gunicorn/uwsgi)
  instead of Flask's built-in dev server.
