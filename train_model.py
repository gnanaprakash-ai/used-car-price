"""
train_model.py
---------------
Trains a used-car price regression model on data/used_cars.csv
and saves the fitted pipeline to model/price_model.joblib.

Run:
    python3 train_model.py

Swap in your own CSV any time — just keep these columns:
    brand, model, year, mileage, fuel_type, transmission,
    owner_count, engine_size, price   (price = target)
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/used_cars.csv"
MODEL_PATH = "model/price_model.joblib"

CATEGORICAL_FEATURES = ["brand", "model", "fuel_type", "transmission"]
NUMERIC_FEATURES = ["year", "mileage", "owner_count", "engine_size"]
TARGET = "price"


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def main():
    df = pd.read_csv(DATA_PATH)

    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

    print("=== Evaluation on held-out test set ===")
    print(f"MAE:  ${mae:,.2f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"R^2:  {r2:.4f}")

    joblib.dump(
        {
            "pipeline": pipeline,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "metrics": {"mae": mae, "mape": mape, "r2": r2},
            "brands_models": (
                df.groupby("brand")["model"].unique().apply(list).to_dict()
            ),
        },
        MODEL_PATH,
    )
    print(f"\nSaved trained pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
