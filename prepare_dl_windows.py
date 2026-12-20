import os
import numpy as np

WINDOW_DIR = "windows"

X_list = []
y_list = []

print("Loading window files...")

for file in os.listdir(WINDOW_DIR):

    if file.endswith(".npz"):

        path = os.path.join(WINDOW_DIR, file)

        data = np.load(path)

        X_list.append(data["X"])
        y_list.append(data["y"])

        print("Loaded:", file, data["X"].shape)

X = np.concatenate(X_list, axis=0)
y = np.concatenate(y_list, axis=0)

print("\nFinal shape:")
print("X:", X.shape)
print("y:", y.shape)

os.makedirs("data", exist_ok=True)

np.save("data/dl_X.npy", X)
np.save("data/dl_y.npy", y)

print("\nSaved to data/ folder.")
