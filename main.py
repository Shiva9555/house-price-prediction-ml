"""House Price Prediction - portfolio project by Kuruva Siva.
Synthetic data + XGBoost regression. Metrics print at runtime.
Run: pip install pandas numpy scikit-learn xgboost && python main.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

rng = np.random.default_rng(42)
n = 1500
df = pd.DataFrame({
    "area_sqft": rng.integers(500, 4000, n),
    "bedrooms": rng.integers(1, 6, n),
    "bathrooms": rng.integers(1, 5, n),
    "age_years": rng.integers(0, 40, n),
    "distance_city_km": rng.uniform(1, 30, n).round(1),
})
df["price"] = (df.area_sqft * 120 + df.bedrooms * 8000 + df.bathrooms * 6000
               - df.age_years * 900 - df.distance_city_km * 2500
               + rng.normal(0, 15000, n)).clip(30000)
df["area_per_bedroom"] = df.area_sqft / df.bedrooms

X, y = df.drop(columns="price"), df.price
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.06, subsample=0.9)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, pred), 2))
print("RMSE:", round(mean_squared_error(y_test, pred) ** 0.5, 2))
print("R2:", round(r2_score(y_test, pred), 4))
print(pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False))
