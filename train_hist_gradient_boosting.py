import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import time
import os

# Load dataset
print("Loading features...")
data = np.load("features/features_all.npz")
X = data["X"]
y = data["y"]
print("X shape:", X.shape)
print("y shape:", y.shape)

# Subsampling to speed-up training if needed
# You can change 300000 to full len(X) later
MAX_SAMPLES = 300000
if len(X) > MAX_SAMPLES:
    X = X[:MAX_SAMPLES]
    y = y[:MAX_SAMPLES]
    print(f"Using {MAX_SAMPLES} samples for faster training.")

# Train/Val split
train_size = int(0.8 * len(X))
X_train, X_val = X[:train_size], X[train_size:]
y_train, y_val = y[:train_size], y[train_size:]
print("Train size:", len(X_train))
print("Validation size:", len(X_val))

# Create model
model = HistGradientBoostingRegressor(
    max_depth=10,
    learning_rate=0.05,
    max_iter=200,
    loss="squared_error",
    random_state=42
)

# Train
print("Training HistGradientBoostingRegressor...")
start = time.time()
model.fit(X_train, y_train)
end = time.time()
print(f"Training finished in {end - start:.2f} seconds.")

# Evaluation
y_pred = model.predict(X_val)

mae = mean_absolute_error(y_val, y_pred)
mse = mean_squared_error(y_val, y_pred)
r2 = r2_score(y_val, y_pred)

print("\n===== Evaluation =====")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/hist_gradient_boosting_regressor.pkl")
print("\nModel saved to models/hist_gradient_boosting_regressor.pkl")
print("Done.")
