import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader

# -----------------------
# Config
# -----------------------

SEQ_LEN = 60
BATCH_SIZE = 512
EPOCHS = 3
TARGET = "ROP"
MAX_ROWS = 200_000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Dataset
# -----------------------

class DrillingDataset(Dataset):

    def __init__(self, df, seq_len, target):

        self.seq_len = seq_len
        self.target = target

        self.y = df[target].values.astype(np.float32)
        self.X = df.drop(columns=[target]).values.astype(np.float32)

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):

        x = self.X[idx:idx+self.seq_len]
        y = self.y[idx+self.seq_len]

        return torch.tensor(x), torch.tensor(y)


# -----------------------
# Model
# -----------------------

class DeepAR(nn.Module):

    def __init__(self, input_size, hidden_size=64, num_layers=2):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.mu = nn.Linear(hidden_size, 1)
        self.sigma = nn.Linear(hidden_size, 1)

        self.softplus = nn.Softplus()

    def forward(self, x):

        out, _ = self.lstm(x)

        h = out[:, -1, :]

        mu = self.mu(h)
        sigma = self.softplus(self.sigma(h)) + 1e-6

        return mu.squeeze(), sigma.squeeze()


# -----------------------
# Loss (Gaussian NLL)
# -----------------------

def gaussian_nll(mu, sigma, y):

    dist = torch.distributions.Normal(mu, sigma)

    loss = -dist.log_prob(y)

    return loss.mean()


# -----------------------
# Load Data
# -----------------------

print("Loading data...")

df = pd.read_csv("data/drilling_data.csv", nrows=MAX_ROWS)

# keep only numeric columns
df = df.select_dtypes(include=[np.number])

df = df.drop(columns=["time"], errors="ignore")

df = df.fillna(method="ffill")

# normalization
df = (df - df.mean()) / (df.std() + 1e-6)

# -----------------------
# Train / Val Split
# -----------------------

split = int(len(df) * 0.8)

train_df = df.iloc[:split]
val_df = df.iloc[split:]

train_dataset = DrillingDataset(train_df, SEQ_LEN, TARGET)
val_dataset = DrillingDataset(val_df, SEQ_LEN, TARGET)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

print("Train samples:", len(train_dataset))
print("Val samples:", len(val_dataset))

# -----------------------
# Model
# -----------------------

input_size = len(df.columns) - 1

model = DeepAR(input_size).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# -----------------------
# Training
# -----------------------

best_val = 1e9

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0

    for x, y in train_loader:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        mu, sigma = model(x)

        loss = gaussian_nll(mu, sigma, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # validation
    model.eval()

    val_loss = 0

    with torch.no_grad():

        for x, y in val_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            mu, sigma = model(x)

            loss = gaussian_nll(mu, sigma, y)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(f"Epoch {epoch+1} | train={train_loss:.4f} | val={val_loss:.4f}")

    torch.save(model.state_dict(), f"results/deepar_epoch{epoch+1}.pt")

    if val_loss < best_val:

        best_val = val_loss
        torch.save(model.state_dict(), "results/deepar_best.pt")

print("Training complete")
