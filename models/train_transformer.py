import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ======================
# Load data
# ======================

X = np.load("../data/dl_X.npy")
y = np.load("../data/dl_y.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)

# ======================
# Positional Encoding
# ======================

class PositionalEncoding(layers.Layer):

    def __init__(self, sequence_length, d_model):
        super().__init__()

        positions = np.arange(sequence_length)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]

        angle_rates = 1 / np.power(10000, (2 * (dims//2)) / np.float32(d_model))
        angle_rads = positions * angle_rates

        pos_encoding = np.zeros((sequence_length, d_model))
        pos_encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])
        pos_encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])

        self.pos_encoding = tf.constant(pos_encoding[np.newaxis, ...], dtype=tf.float32)

    def call(self, inputs):
        return inputs + self.pos_encoding[:, :tf.shape(inputs)[1], :]

# ======================
# Build Transformer
# ======================

seq_len = X.shape[1]
n_features = X.shape[2]

inputs = layers.Input(shape=(seq_len, n_features))

x = layers.Dense(64)(inputs)

x = PositionalEncoding(seq_len, 64)(x)

attention = layers.MultiHeadAttention(
    num_heads=4,
    key_dim=64
)(x, x)

x = layers.Add()([x, attention])
x = layers.LayerNormalization()(x)

ff = layers.Dense(128, activation="relu")(x)
ff = layers.Dense(64)(ff)

x = layers.Add()([x, ff])
x = layers.LayerNormalization()(x)

x = layers.GlobalAveragePooling1D()(x)

outputs = layers.Dense(1)(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ======================
# Train
# ======================

history = model.fit(
    X,
    y,
    epochs=30,
    batch_size=32,
    validation_split=0.2
)

# ======================
# Save model
# ======================

model.save("../results/transformer_model.keras")

print("✅ Transformer model saved.")
