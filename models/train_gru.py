import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os

# ===========================
# Load Data
# ===========================
print("[INFO] Loading data...")

X = np.load("data/dl_X.npy")
y = np.load("data/dl_y.npy")

print("[INFO] Original X shape:", X.shape)
print("[INFO] Original y shape:", y.shape)

# Train / Validation split (80/20)
split_idx = int(X.shape[0] * 0.8)

X_train, y_train = X[:split_idx], y[:split_idx]
X_val,   y_val   = X[split_idx:], y[split_idx:]

print("[INFO] Train X shape:", X_train.shape)
print("[INFO] Val   X shape:", X_val.shape)

timesteps  = X_train.shape[1]
features   = X_train.shape[2]

# ===========================
# Build GRU Model
# ===========================
print("[INFO] Building GRU model with input shape:", (timesteps, features))

model = Sequential([
    GRU(64, return_sequences=True, input_shape=(timesteps, features)),
    Dropout(0.2),

    GRU(32),
    Dropout(0.2),

    Dense(32, activation="relu"),
    Dropout(0.2),

    Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ===========================
# Callbacks
# ===========================
checkpoint_dir = "models/checkpoints_gru"
os.makedirs(checkpoint_dir, exist_ok=True)

best_model_path = os.path.join(checkpoint_dir, "best_gru_model.keras")

checkpoint = ModelCheckpoint(
    best_model_path,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# ===========================
# Train GRU
# ===========================
print("[INFO] Starting GRU training...")

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=256,
    shuffle=True,
    callbacks=[checkpoint, early_stop],
    verbose=1
)

# ===========================
# Save Final Model
# ===========================
final_path = "models/checkpoints_gru/final_gru_model.keras"
model.save(final_path)
print("[INFO] Final GRU model saved to:", final_path)

# ===========================
# Summary Output
# ===========================
train_loss = history.history["loss"][-1]
train_mae  = history.history["mae"][-1]

val_loss   = history.history["val_loss"][-1]
val_mae    = history.history["val_mae"][-1]

print("\n[RESULT] GRU Training Summary:")
print(f"Train Loss : {train_loss:.4f}")
print(f"Train MAE  : {train_mae:.4f}")
print(f"Val Loss   : {val_loss:.4f}")
print(f"Val MAE    : {val_mae:.4f}")
