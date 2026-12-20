import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import time
import os

# ----------------------------------------------------------
# 1. Load features
# ----------------------------------------------------------
print("Loading features...")
data = np.load("features/features_all.npz")
X = data["X"]
y = data["y"]

print("Feature shape:", X.shape)
print("Target shape:", y.shape)

# ----------------------------------------------------------
# 2. Train/Test split
# ----------------------------------------------------------
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------------
# 3. XGBoost Model (optimized for speed)
# ----------------------------------------------------------
model = xgb.XGBRegressor(
    n_estimators=300,         # تعداد درخت‌ها
    max_depth=8,             # عمق مناسب
    learning_rate=0.05,      # نرخ یادگیری نرم
    subsample=0.8,           # ساب‌سمپل برای سرعت
    colsample_bytree=0.8,    # ساب‌سمپل ویژگی‌ها
    tree_method="hist",      # سریع‌ترین حالت CPU
    objective="reg:squarederror",
    n_jobs=-1,
    random_state=42
)

# ----------------------------------------------------------
# 4. Train
# ----------------------------------------------------------
print("Training XGBoost Regressor...")

start_time = time.time()
model.fit(X_train, y_train)
end_time = time.time()

print(f"Training finished in {end_time - start_time:.2f} seconds.")

# ----------------------------------------------------------
# 5. Evaluation
# ----------------------------------------------------------
print("Evaluating model...")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R²  :", r2)

# ----------------------------------------------------------
# 6. Save model
# ----------------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/xgboost_regressor.pkl")
print("Model saved to models/xgboost_regressor.pkl")

# ----------------------------------------------------------
# 7. Save feature importance
# ----------------------------------------------------------
importance = model.feature_importances_
np.save("models/xgboost_feature_importance.npy", importance)
print("Feature importance saved.")
