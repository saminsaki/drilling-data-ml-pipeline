import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# =============================
# Settings
# =============================
DATA_PATH = "data/drilling_data.csv"
TARGET = "ROP"

SEQ_LEN = 60
MAX_ROWS = 200000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# Metrics
# =============================
def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100


# =============================
# Dataset
# =============================
class DrillingDataset(torch.utils.data.Dataset):

    def __init__(self, data_values, seq_len, target_idx):

        self.data = data_values.astype(np.float32)

        self.seq_len = seq_len

        self.target_idx = target_idx

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):

        x = self.data[idx:idx + self.seq_len]

        y = self.data[idx + self.seq_len, self.target_idx]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32)
        )


# =============================
# DeepAR
# =============================
class DeepAR(nn.Module):

    def __init__(self, input_size, hidden_size=64):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True
        )

        self.mu = nn.Linear(hidden_size, 1)

        self.sigma = nn.Linear(hidden_size, 1)

    def forward(self, x):

        out, _ = self.lstm(x)

        h = out[:, -1]

        mu = self.mu(h)

        sigma = torch.exp(self.sigma(h))

        return mu.squeeze(-1), sigma.squeeze(-1)


# =============================
# TFT Local (exact architecture used in training)
# =============================
class TFTLocal(nn.Module):

    def __init__(self, input_dim, d_model=64, n_heads=4):

        super().__init__()

        self.project = nn.Linear(input_dim, d_model)

        self.encoder = nn.GRU(
            d_model,
            d_model,
            batch_first=True
        )

        self.attn = nn.MultiheadAttention(
            d_model,
            num_heads=n_heads,
            batch_first=True
        )

        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

        self.output = nn.Linear(d_model, 1)

    def forward(self, x):

        x = self.project(x)

        enc_out, _ = self.encoder(x)

        attn_out, _ = self.attn(enc_out, enc_out, enc_out)

        gate = self.gate(attn_out)

        fused = gate * attn_out + (1 - gate) * enc_out

        last_step = fused[:, -1, :]

        return self.output(last_step).squeeze(-1)


# =============================
# Load checkpoints
# =============================
print("Detecting architectures from checkpoints...")

deepar_state = torch.load(
    "results/deepar_best.pt",
    map_location=DEVICE
)

tft_state = torch.load(
    "results/tft_local_best.pt",
    map_location=DEVICE
)

# detect input sizes
deepar_input_size = deepar_state["lstm.weight_ih_l0"].shape[1]

tft_input_size = tft_state["project.weight"].shape[1]

print("DeepAR Input Size:", deepar_input_size)
print("TFT Input Size:", tft_input_size)


# =============================
# Load Data
# =============================
print("Loading data...")

df = pd.read_csv(DATA_PATH, nrows=MAX_ROWS)

df = df.select_dtypes(include=[np.number])

df = df.ffill()

df = (df - df.mean()) / (df.std() + 1e-6)


# =============================
# Fix column mismatch
# =============================
required_cols = max(
    deepar_input_size,
    tft_input_size
)

if len(df.columns) < required_cols:

    print("Padding missing columns...")

    missing = required_cols - len(df.columns)

    for i in range(missing):
        df[f"dummy_{i}"] = 0.0


# =============================
# Target column
# =============================
if TARGET not in df.columns:

    raise ValueError(
        f"TARGET column '{TARGET}' not found.\n"
        f"Available columns:\n{df.columns.tolist()}"
    )

target_idx = df.columns.get_loc(TARGET)


# =============================
# Dataset
# =============================
dataset = DrillingDataset(
    df.values,
    SEQ_LEN,
    target_idx
)

test_size = int(len(dataset) * 0.2)

train_size = len(dataset) - test_size

_, test_dataset = torch.utils.data.random_split(
    dataset,
    [train_size, test_size]
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=512,
    shuffle=False
)


# =============================
# Load models
# =============================
print("Loading models...")

deepar = DeepAR(
    input_size=deepar_input_size
).to(DEVICE)

deepar.load_state_dict(deepar_state)

deepar.eval()

tft = TFTLocal(
    input_dim=tft_input_size,
    d_model=64
).to(DEVICE)

tft.load_state_dict(tft_state)

tft.eval()

print("Models loaded successfully ✅")


# =============================
# Evaluation
# =============================
def evaluate(model, probabilistic=False):

    y_true = []
    y_pred = []

    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(DEVICE)

            if probabilistic:

                x = x[:, :, :deepar_input_size]

                mu, _ = model(x)

                pred = mu

            else:

                x = x[:, :, :tft_input_size]

                pred = model(x)

            y_true.extend(y.numpy())

            y_pred.extend(pred.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mape_value = mape(y_true, y_pred)

    return mae, rmse, mape_value, y_true, y_pred


# =============================
# Run evaluation
# =============================
print("Evaluating DeepAR...")

mae_d, rmse_d, mape_d, y_real, y_deepar = evaluate(
    deepar,
    probabilistic=True
)

print("Evaluating TFT...")

mae_t, rmse_t, mape_t, _, y_tft = evaluate(
    tft,
    probabilistic=False
)


# =============================
# Results
# =============================
print("\n" + "=" * 50)
print("FINAL RESULTS")
print("=" * 50)

print(
    f"DeepAR -> "
    f"MAE: {mae_d:.4f} | "
    f"RMSE: {rmse_d:.4f} | "
    f"MAPE: {mape_d:.2f}%"
)

print(
    f"TFT -> "
    f"MAE: {mae_t:.4f} | "
    f"RMSE: {rmse_t:.4f} | "
    f"MAPE: {mape_t:.2f}%"
)

print("=" * 50)


# =============================
# Plot
# =============================
os.makedirs("results", exist_ok=True)

plt.figure(figsize=(14, 6))

plt.plot(
    y_real[:300],
    label="Actual",
    color="black",
    linewidth=2
)

plt.plot(
    y_deepar[:300],
    label="DeepAR",
    alpha=0.7
)

plt.plot(
    y_tft[:300],
    label="TFT",
    alpha=0.7
)

plt.title("ROP Prediction Comparison")

plt.xlabel("Time Step")

plt.ylabel("Normalized ROP")

plt.legend()

plt.tight_layout()

plot_path = "results/model_comparison.png"

plt.savefig(plot_path)

print("✅ Plot saved to:", plot_path)

plt.show()

