import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# =========================
# تنظیمات
# =========================
DATA_PATH = "../data/drilling_data.csv"
TARGET = "ROP"

SEQ_LEN = 60
BATCH_SIZE = 512
EPOCHS = 3
LR = 1e-3

# فقط بخشی از داده برای تست سریع
MAX_ROWS = 200_000   # اگر خواستی 500000 بگذار
NUM_WORKERS = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULT_DIR = "../results"
os.makedirs(RESULT_DIR, exist_ok=True)

# =========================
# دیتاست
# =========================
class DrillingDataset(Dataset):
    def __init__(self, csv_path, target_name, seq_len, max_rows=None):
        print(f"Loading data from: {csv_path}")
        if max_rows is not None:
            df = pd.read_csv(csv_path, nrows=max_rows)
            print(f"Using first {len(df):,} rows only")
        else:
            df = pd.read_csv(csv_path)

        numeric_cols = [c for c in df.columns if df[c].dtype != "object"]
        self.columns = numeric_cols
        self.target_idx = numeric_cols.index(target_name)
        self.seq_len = seq_len

        data = df[numeric_cols].fillna(0).astype(np.float32).values

        # نرمال‌سازی
        self.mean = data.mean(axis=0)
        self.std = data.std(axis=0) + 1e-6
        self.data = (data - self.mean) / self.std

        print("Data shape:", self.data.shape)
        print("Target:", target_name, "| index:", self.target_idx)

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + self.seq_len, self.target_idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor([y], dtype=torch.float32)

# =========================
# مدل
# =========================
class SimpleTFT(nn.Module):
    def __init__(self, input_dim, d_model=64, n_heads=4):
        super().__init__()
        self.project = nn.Linear(input_dim, d_model)
        self.encoder = nn.GRU(d_model, d_model, batch_first=True)
        self.attn = nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True)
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
        return self.output(last_step)

# =========================
# آموزش و ارزیابی
# =========================
def run_epoch(model, loader, optimizer, criterion, training=True):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_count = 0

    for batch_idx, (xb, yb) in enumerate(loader):
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            pred = model(xb)
            loss = criterion(pred, yb)

            if training:
                loss.backward()
                optimizer.step()

        bs = xb.size(0)
        total_loss += loss.item() * bs
        total_count += bs

        if batch_idx % 100 == 0:
            mode = "Train" if training else "Val"
            print(f"{mode} Batch {batch_idx}/{len(loader)} - Loss: {loss.item():.6f}")

    return total_loss / total_count

# =========================
# main
# =========================
def main():
    dataset = DrillingDataset(
        DATA_PATH,
        TARGET,
        SEQ_LEN,
        max_rows=MAX_ROWS
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    model = SimpleTFT(input_dim=dataset.data.shape[1]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    print("Device:", DEVICE)
    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))

    best_val = float("inf")

    for epoch in range(EPOCHS):
        print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")
        start = time.time()

        train_loss = run_epoch(model, train_loader, optimizer, criterion, training=True)
        val_loss = run_epoch(model, val_loader, optimizer, criterion, training=False)

        elapsed = time.time() - start
        print(f"Epoch {epoch+1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}, time={elapsed:.1f}s")

        # ذخیره هر epoch
        ckpt_path = os.path.join(RESULT_DIR, f"tft_local_epoch{epoch+1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print("Saved:", ckpt_path)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(RESULT_DIR, "tft_local_best.pt")
            torch.save(model.state_dict(), best_path)
            print("New best model saved:", best_path)

if __name__ == "__main__":
    main()

