import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

FILE = "data/drilling_data_enriched.csv"
DOWNSAMPLE = 50
ANOMALY_PERCENTILE = 99.5

os.makedirs("results", exist_ok=True)

print("Loading sampled data safely...")

cols = [
    "depth",
    "kmeans_cluster",
    "ae_recon_err",
    "gmm_nll"
]

gmm_cols = [f"gmm_prob_{i}" for i in range(5)]
cols += gmm_cols

df = pd.read_csv(
    FILE,
    usecols=cols,
    skiprows=lambda x: x % DOWNSAMPLE != 0 and x != 0
)

print("Rows loaded:", len(df))


# -------------------------
# Lithology segmentation
# -------------------------

plt.figure(figsize=(6,10))
plt.scatter(df["kmeans_cluster"], df["depth"], s=1)
plt.gca().invert_yaxis()
plt.title("Lithology Segmentation (KMeans)")
plt.xlabel("Cluster")
plt.ylabel("Depth")

plt.savefig("results/lithology_clusters.png", dpi=300)
plt.close()


# -------------------------
# Transition zones
# -------------------------

df["gmm_max_prob"] = df[gmm_cols].max(axis=1)

plt.figure(figsize=(6,10))
plt.scatter(df["gmm_max_prob"], df["depth"], s=1)
plt.gca().invert_yaxis()
plt.title("Transition Zones (GMM Probability)")
plt.xlabel("Max Probability")
plt.ylabel("Depth")

plt.savefig("results/transition_zones.png", dpi=300)
plt.close()


# -------------------------
# Anomaly detection
# -------------------------

score = (
    (df["ae_recon_err"] - df["ae_recon_err"].mean()) / df["ae_recon_err"].std()
    +
    (df["gmm_nll"] - df["gmm_nll"].mean()) / df["gmm_nll"].std()
)

threshold = np.percentile(score, ANOMALY_PERCENTILE)

plt.figure(figsize=(6,10))
plt.scatter(score, df["depth"], s=1)
plt.axvline(threshold, color="red")
plt.gca().invert_yaxis()
plt.title("Drilling Anomaly Detection")
plt.xlabel("Anomaly Score")
plt.ylabel("Depth")

plt.savefig("results/anomaly_detection.png", dpi=300)
plt.close()


print("EDA plots saved in results/")

