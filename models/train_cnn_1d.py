import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("Loading DL data...")
X = np.load("data/dl_X.npy")
y = np.load("data/dl_y.npy")

print("Data shape:", X.shape)

# ====================================================
# To speed up: 300k sample subset for first training
# ====================================================
X_train, _, y_train, _ = train_test_split(
    X, y,
    train_size=300000,
    random_state=42,
    shuffle=True
)

print("Training on:", X_train.shape)

model = Sequential([
    Conv1D(64, kernel_size=3, activation='relu', padding='same', input_shape=(30, 34)),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Conv1D(128, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Conv1D(256, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Flatten(),

    Dense(256, activation='relu'),
    Dropout(0.3),

    Dense(128, activation='relu'),
    Dropout(0.2),

    Dense(1)   # regression output
])

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="mse",
    metrics=["mae"]
)

model.summary()

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6
)

history = model.fit(
    X_train,
    y_train,
    epochs=25,
    batch_size=512,
    validation_split=0.1,
    callbacks=[early_stop, reduce_lr],
    shuffle=True
)

model.save("models/cnn_1d_model.h5")
print("Model saved successfully!")
