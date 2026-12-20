import os
import numpy as np

WINDOW_DIR = "windows"
OUTPUT_FILE = "features/features_all.npz"

def load_all_windows():
    X_list = []
    y_list = []

    for file in os.listdir(WINDOW_DIR):
        if file.endswith(".npz"):
            path = os.path.join(WINDOW_DIR, file)
            data = np.load(path)

            X_list.append(data["X"])
            y_list.append(data["y"])

            print("Loaded:", file, data["X"].shape)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    return X, y


def feature_engineering(X):

    mean = X.mean(axis=1)
    std = X.std(axis=1)
    vmin = X.min(axis=1)
    vmax = X.max(axis=1)
    vrange = vmax - vmin
    last = X[:, -1, :]

    X_features = np.concatenate(
        [mean, std, vmin, vmax, vrange, last],
        axis=1
    )

    return X_features


if __name__ == "__main__":

    print("Loading window data...")
    X, y = load_all_windows()

    print("Running feature engineering...")
    X_features = feature_engineering(X)

    print("Saving features...")
    np.savez_compressed(
        OUTPUT_FILE,
        X=X_features,
        y=y
    )

    print("Done.")
    print("Feature shape:", X_features.shape)

