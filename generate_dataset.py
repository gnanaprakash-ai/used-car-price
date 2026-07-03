"""
generate_dataset.py
--------------------
Creates a synthetic but realistic used-car dataset (data/used_cars.csv)
for training the price prediction model.

Replace this with your own real dataset any time — just make sure the
column names match what train_model.py expects:
brand, model, year, mileage, fuel_type, transmission, owner_count,
engine_size, price
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1500

brands_models = {
    "Toyota":   ["Corolla", "Camry", "RAV4", "Innova"],
    "Honda":    ["Civic", "Accord", "City", "CR-V"],
    "Ford":     ["Focus", "Fiesta", "EcoSport", "Mustang"],
    "Hyundai":  ["i20", "Creta", "Verna", "Elantra"],
    "BMW":      ["3 Series", "5 Series", "X1", "X3"],
    "Maruti":   ["Swift", "Baleno", "Dzire", "Ertiga"],
    "Volkswagen": ["Polo", "Vento", "Tiguan", "Passat"],
    "Tesla":    ["Model 3", "Model Y"],
}

fuel_types = ["Petrol", "Diesel", "Electric", "Hybrid"]
transmissions = ["Manual", "Automatic"]

# Base "brand prestige" multiplier — pushes premium brands to higher prices
brand_multiplier = {
    "Toyota": 1.0, "Honda": 1.0, "Ford": 0.9, "Hyundai": 0.85,
    "BMW": 2.2, "Maruti": 0.65, "Volkswagen": 1.1, "Tesla": 2.6,
}

rows = []
current_year = 2026

for _ in range(N):
    brand = np.random.choice(list(brands_models.keys()))
    model = np.random.choice(brands_models[brand])
    year = np.random.randint(2008, current_year)
    age = current_year - year

    fuel_type = "Electric" if brand == "Tesla" else np.random.choice(fuel_types, p=[0.45, 0.35, 0.05, 0.15])
    transmission = np.random.choice(transmissions, p=[0.4, 0.6])

    # Mileage roughly correlates with age, plus noise
    mileage = max(500, int(np.random.normal(age * 12000, 8000)))

    owner_count = np.random.choice([1, 2, 3, 4], p=[0.5, 0.3, 0.15, 0.05])
    engine_size = round(np.random.uniform(1.0, 4.0), 1) if fuel_type != "Electric" else 0.0

    # --- price formula (synthetic ground truth with noise) ---
    base_price = 32000 * brand_multiplier[brand]
    depreciation = base_price * (0.92 ** age)              # ~8% value loss per year
    mileage_penalty = mileage * 0.05                        # wear cost
    owner_penalty = (owner_count - 1) * 400                 # each extra owner
    engine_bonus = engine_size * 900
    transmission_bonus = 800 if transmission == "Automatic" else 0
    fuel_bonus = {"Electric": 3000, "Hybrid": 1500, "Diesel": 500, "Petrol": 0}[fuel_type]

    noise = np.random.normal(0, 900)

    price = (depreciation - mileage_penalty - owner_penalty
             + engine_bonus + transmission_bonus + fuel_bonus + noise)
    price = max(800, round(price, -1))  # floor + round to nearest 10

    rows.append({
        "brand": brand,
        "model": model,
        "year": year,
        "mileage": mileage,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "owner_count": owner_count,
        "engine_size": engine_size,
        "price": price,
    })

df = pd.DataFrame(rows)
df.to_csv("data/used_cars.csv", index=False)
print(f"Wrote {len(df)} rows to data/used_cars.csv")
print(df.head())
