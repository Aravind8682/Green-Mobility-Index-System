import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error

# -----------------------------
# Synthetic Data Generation
# -----------------------------

np.random.seed(2500)

modes = [
    "CarOnly",
    "Motorcycle_ScooterOnly",
    "PublicBusOnly",
    "MRT_LRTOnly",
    "Taxi_PrivateHireCarOnly",
    "PrivateCharteredBus_VanOnly",
    "Lorry_PickupOnly",
    "NoTransportRequired"
]

emission_factors = {
    "CarOnly": 0.192,
    "Motorcycle_ScooterOnly": 0.103,
    "PublicBusOnly": 0.105,
    "MRT_LRTOnly": 0.041,
    "Taxi_PrivateHireCarOnly": 0.192,
    "PrivateCharteredBus_VanOnly": 0.120,
    "Lorry_PickupOnly": 0.250,
    "NoTransportRequired": 0.0
}

data = []

for _ in range(2500):

    mode = np.random.choice(modes)
    distance = np.random.uniform(1, 60)
    trips = np.random.randint(1, 10)
    travel_time = np.random.uniform(10, 180)

    emission = distance * emission_factors[mode]
    emission_normalized = np.log1p(emission)
    distance_penalty = 0.02 * (distance ** 1.1)
    efficiency = distance / (travel_time + 1)

    base_score = 100 - (emission_normalized * 8) - distance_penalty + (efficiency * 2)
    eco_score = base_score + np.random.normal(0, 1.2)
    eco_score = max(10, min(100, eco_score))

    data.append([mode, distance, trips, travel_time, eco_score])

df = pd.DataFrame(data, columns=[
    "Mode",
    "Distance",
    "Trips_per_Week",
    "Travel_Time",
    "EcoScore"
])

# -----------------------------
# Model Training
# -----------------------------

X = df.drop("EcoScore", axis=1)
y = df["EcoScore"]

categorical_features = ["Mode"]
numeric_features = ["Distance", "Trips_per_Week", "Travel_Time"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=3,
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)

r2 = r2_score(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print(f"Model R2: {round(r2, 3)}")
print(f"Model RMSE: {round(rmse, 3)}")

# -----------------------------
# Feature Importance Plot
# -----------------------------

feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
importances = pipeline.named_steps["model"].feature_importances_

plt.figure(figsize=(8,5))
plt.barh(feature_names, importances)
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("static/feature_importance.png")
plt.close()

# -----------------------------
# Save Model
# -----------------------------

joblib.dump(pipeline, "model.pkl")
print("Model saved successfully.")