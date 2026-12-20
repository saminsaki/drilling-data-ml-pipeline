# models/unsupervised_enrich.py
import os
import json
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------
# Config
# ---------------------------
DATA_DIR = "data"
X_PATH = os.path.join(DATA_DIR, "dl_X.npy")          # required
Y_PATH = os.path.join(DATA_DIR, "dl_y.npy")          # optional (not used, just for alignment check)
CSV_PATH = os.path.join(DATA_DIR, "drilling_data.csv")  # optional (only for nicer export)

OUT_DIR = os.path.join(DATA_DIR, "unsupervised")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42

# clustering
N_CLUSTERS = 5

# autoencoder
AE_LATENT_DIM = 8
AE_HIDDEN_1 = 64
AE_HIDDEN_2 = 32
AE_EPOCHS = 50
AE_LR = 1e-3
AE_BATCH_SIZE = 2048

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------
# Utilities
# ---------------------------
def load_npy(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    return np.load(path, allow_pickle=False)


def windows_to_features(X: np.ndarray, mode: str = "mean_std") -> np.ndarray:
    """
    Convert windowed timeseries X into fixed-length features.

    Expected X shapes:
      - (N, T, F)  -> returns (N, 2F) for mean_std
      - (N, F)     -> returns (N, F) (already fixed)
      - (T, F)     -> returns (1, 2F) for mean_std (single sample)
    """
    if X.ndim == 2:
        # (N, F) already fixed
        return X

    if X.ndim == 3:
        # (N, T, F)
        if mode == "mean_std":
            mu = X.mean(axis=1)          # (N, F)
            sd = X.std(axis=1)           # (N, F)
            return np.concatenate([mu, sd], axis=1)  # (N, 2F)
        elif mode == "flatten":
            N, T, F = X.shape
            return X.reshape(N, T * F)
        else:
            raise ValueError("mode must be 'mean_std' or 'flatten'")

    if X.ndim == 1:
        return X.reshape(1, -1)

    raise ValueError(f"Unsupported X shape: {X.shape}")


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden1: int, hidden2: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat


def train_autoencoder(X_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Train AE on X_scaled and return:
      - latent Z (N, latent_dim)
      - reconstruction error per sample (N,)
      - training info
    """
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(X_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=AE_BATCH_SIZE, shuffle=True, drop_last=False)

    model = Autoencoder(
        input_dim=X_scaled.shape[1],
        hidden1=AE_HIDDEN_1,
        hidden2=AE_HIDDEN_2,
        latent_dim=AE_LATENT_DIM,
    ).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=AE_LR)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(1, AE_EPOCHS + 1):
        epoch_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.size(0)

        epoch_loss /= len(dataset)
        if epoch == 1 or epoch % 10 == 0 or epoch == AE_EPOCHS:
            print(f"[AE] Epoch {epoch:03d}/{AE_EPOCHS}  loss={epoch_loss:.6f}")

    # inference
    model.eval()
    with torch.no_grad():
        X_dev = X_tensor.to(DEVICE)
        Z = model.encoder(X_dev).cpu().numpy()
        recon = model(X_dev).cpu().numpy()

    # reconstruction error per sample (MSE across features)
    recon_err = ((X_scaled - recon) ** 2).mean(axis=1)

    info = {
        "device": DEVICE,
        "epochs": AE_EPOCHS,
        "lr": AE_LR,
        "batch_size": AE_BATCH_SIZE,
        "input_dim": int(X_scaled.shape[1]),
        "latent_dim": int(AE_LATENT_DIM),
        "hidden1": int(AE_HIDDEN_1),
        "hidden2": int(AE_HIDDEN_2),
    }
    return Z, recon_err, info


def main():
    print("=== Unsupervised Enrichment ===")
    print("Loading X...")
    X = load_npy(X_PATH)
    print(f"X shape: {X.shape}, dtype={X.dtype}")

    if os.path.exists(Y_PATH):
        y = load_npy(Y_PATH)
        print(f"y shape: {y.shape}, dtype={y.dtype}")
        # soft alignment check (only if same first dim)
        if X.ndim >= 1 and y.ndim >= 1 and X.shape[0] != y.shape[0]:
            print("[WARN] X and y first dimension mismatch. This is OK for unsupervised features, but check your pipeline.")

    # 1) Convert windows to fixed-length features
    print("Converting windowed X -> fixed features (mean+std over time)...")
    X_feat = windows_to_features(X, mode="mean_std")
    print(f"X_feat shape: {X_feat.shape}")

    # 2) Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_feat)

    # Save scaler params for reproducibility
    scaler_params = {
        "mean_": scaler.mean_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "var_": scaler.var_.tolist(),
        "n_features_in_": int(scaler.n_features_in_),
    }
    with open(os.path.join(OUT_DIR, "scaler_params.json"), "w") as f:
        json.dump(scaler_params, f, indent=2)

    # 3) KMeans
    print("Running KMeans...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    kmeans_cluster = kmeans.fit_predict(X_scaled)

    # 4) GMM
    print("Running GMM...")
    gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type="full", random_state=RANDOM_STATE)
    gmm.fit(X_scaled)
    gmm_cluster = gmm.predict(X_scaled)
    gmm_probs = gmm.predict_proba(X_scaled)  # (N, K)
    gmm_nll = -gmm.score_samples(X_scaled)   # higher => more anomalous / less likely

    # 5) Autoencoder
    print("Training Autoencoder...")
    Z, recon_err, ae_info = train_autoencoder(X_scaled)

    # 6) Collect outputs
    N = X_scaled.shape[0]
    out = {
        "kmeans_cluster": kmeans_cluster.astype(np.int32),
        "gmm_cluster": gmm_cluster.astype(np.int32),
        "gmm_nll": gmm_nll.astype(np.float32),
        "ae_recon_err": recon_err.astype(np.float32),
    }
    for i in range(N_CLUSTERS):
        out[f"gmm_prob_{i}"] = gmm_probs[:, i].astype(np.float32)
    for j in range(Z.shape[1]):
        out[f"ae_z_{j}"] = Z[:, j].astype(np.float32)

    # 7) Save as npy
    print("Saving outputs...")
    np.save(os.path.join(OUT_DIR, "unsup_features.npy"), out)

    # 8) Save as csv (with index alignment)
    out_df = pd.DataFrame(out)
    out_df.to_csv(os.path.join(OUT_DIR, "unsup_features.csv"), index=False)

    # 9) If original csv exists, join and save enriched csv
    if os.path.exists(CSV_PATH):
        try:
            base = pd.read_csv(CSV_PATH)
            if len(base) == len(out_df):
                enriched = pd.concat([base.reset_index(drop=True), out_df.reset_index(drop=True)], axis=1)
                enriched.to_csv(os.path.join(OUT_DIR, "drilling_data_enriched.csv"), index=False)
                print(f"Saved: {os.path.join(OUT_DIR, 'drilling_data_enriched.csv')}")
            else:
                print(f"[WARN] drilling_data.csv rows={len(base)} != features rows={len(out_df)}; skip merge.")
        except Exception as e:
            print(f"[WARN] Could not merge with drilling_data.csv: {e}")

    # 10) Save meta
    meta = {
        "N_CLUSTERS": N_CLUSTERS,
        "RANDOM_STATE": RANDOM_STATE,
        "feature_mode": "mean_std",
        "X_original_shape": list(X.shape),
        "X_feat_shape": list(X_feat.shape),
        "ae_info": ae_info,
    }
    with open(os.path.join(OUT_DIR, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Done.")
    print(f"Outputs in: {OUT_DIR}")
    print(" - unsup_features.csv")
    print(" - unsup_features.npy")
    print(" - scaler_params.json")
    print(" - run_meta.json")
    if os.path.exists(os.path.join(OUT_DIR, "drilling_data_enriched.csv")):
        print(" - drilling_data_enriched.csv")


if __name__ == "__main__":
    main()
