import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    BatchNormalization,
    MaxPooling1D,
    GRU,
    Dropout,
    Dense
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split

print("Loading data...")

X = np.load("data/dl_X.npy")   # همان‌طور که در LSTM اصلاح کردی
y = np.load("data/dl_y.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)

MAX_SAMPLES = 300000
X = X[:MAX_SAMPLES]
y = y[:MAX_SAMPLES]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train:", X_train.shape)
print("Val:", X_val.shape)

# ---------- Model ----------

inputs = Input(shape=(X.shape[1], X.shape[2]))

x = Conv1D(32, 3, activation="relu", padding="same")(inputs)
x = BatchNormalization()(x)
x = MaxPooling1D(2)(x)

x = Conv1D(64, 3, activation="relu", padding="same")(x)
x = BatchNormalization()(x)

x = GRU(64, return_sequences=False)(x)

x = Dropout(0.3)(x)
x = Dense(64, activation="relu")(x)
outputs = Dense(1)(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=["mae"]
)

model.summary()

callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ReduceLROnPlateau(patience=3, factor=0.3),
    ModelCheckpoint("results/cnn_gru_best.keras", save_best_only=True)
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=256,
    callbacks=callbacks
)

model.save("results/cnn_gru_final.keras")

print("✅ CNN-GRU training completed.")
