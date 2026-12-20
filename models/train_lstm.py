import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split


def load_data(x_path="data/dl_X.npy", y_path="data/dl_y.npy", test_size=0.2, random_state=42):
    print(f"[INFO] Loading data from:\n  X: {x_path}\n  y: {y_path}")
    X = np.load(x_path)
    y = np.load(y_path)

    print(f"[INFO] Original X shape: {X.shape}")
    print(f"[INFO] Original y shape: {y.shape}")

    # Ensure y is 1D
    if len(y.shape) > 1 and y.shape[1] == 1:
        y = y.reshape(-1)
        print(f"[INFO] Reshaped y to: {y.shape}")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    print(f"[INFO] Train X shape: {X_train.shape}, y: {y_train.shape}")
    print(f"[INFO] Val   X shape: {X_val.shape}, y: {y_val.shape}")

    return X_train, X_val, y_train, y_val


def build_lstm_model(input_shape):
    """
    input_shape: (timesteps, features)
    Example from your data: (30, 34)
    """
    print(f"[INFO] Building LSTM model with input shape: {input_shape}")

    model = Sequential()
    model.add(Input(shape=input_shape))

    # First LSTM layer (return_sequences=True for possible stacking / future CNN-LSTM hybrid)
    model.add(LSTM(64, return_sequences=True))
    model.add(Dropout(0.2))

    # Second LSTM layer
    model.add(LSTM(32))
    model.add(Dropout(0.2))

    # Dense layers
    model.add(Dense(32, activation="relu"))
    model.add(Dropout(0.1))

    # Output layer for regression (e.g., ROP / PP)
    model.add(Dense(1, activation="linear"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"]
    )

    model.summary()
    return model


def train_lstm(
    x_path="data/dl_X.npy",
    y_path="data/dl_y.npy",
    batch_size=256,
    epochs=20,
    test_size=0.2,
    random_state=42,
    model_dir="models/checkpoints_lstm"
):
    # Ensure model directory exists
    os.makedirs(model_dir, exist_ok=True)

    # 1. Load data
    X_train, X_val, y_train, y_val = load_data(
        x_path=x_path,
        y_path=y_path,
        test_size=test_size,
        random_state=random_state
    )

    # 2. Build model
    timesteps = X_train.shape[1]
    n_features = X_train.shape[2]
    input_shape = (timesteps, n_features)

    model = build_lstm_model(input_shape=input_shape)

    # 3. Callbacks
    checkpoint_path = os.path.join(model_dir, "best_lstm_model.keras")
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    # 4. Train
    print("[INFO] Starting LSTM training...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # 5. Save final model
    final_model_path = os.path.join(model_dir, "final_lstm_model.keras")
    model.save(final_model_path)
    print(f"[INFO] Final LSTM model saved to: {final_model_path}")
    print(f"[INFO] Best LSTM model (checkpoint) saved to: {checkpoint_path}")

    # 6. Print last epoch metrics
    last_epoch = len(history.history["loss"]) - 1
    train_loss = history.history["loss"][last_epoch]
    val_loss = history.history["val_loss"][last_epoch]
    train_mae = history.history["mae"][last_epoch]
    val_mae = history.history["val_mae"][last_epoch]

    print("\n[RESULT] LSTM Training Summary:")
    print(f"  Epochs run   : {last_epoch + 1}")
    print(f"  Train Loss   : {train_loss:.4f}")
    print(f"  Val   Loss   : {val_loss:.4f}")
    print(f"  Train MAE    : {train_mae:.4f}")
    print(f"  Val   MAE    : {val_mae:.4f}")

    return history


if __name__ == "__main__":
    # You can adjust epochs / batch_size if training is slow
    train_lstm(
        x_path="data/dl_X.npy",
        y_path="data/dl_y.npy",
        batch_size=256,   # if RAM is low, try 128
        epochs=20,        # can reduce to 10–15 for first run
        test_size=0.2,
        random_state=42,
        model_dir="models/checkpoints_lstm"
    )
