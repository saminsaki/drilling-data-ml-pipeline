import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

print("Loading features...")

data = np.load("features/features_all.npz")

X = data["X"]
y = data["y"]

print("Feature shape:", X.shape)

print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Random Forest Regressor...")

model = RandomForestRegressor(
    n_estimators=20,
    max_depth=10,
    min_samples_split=50,
    min_samples_leaf=20,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

print("Evaluating...")

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

print("Saving model...")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/random_forest_regressor.pkl")

print("✅ Regression model saved")

