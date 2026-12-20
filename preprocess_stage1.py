import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# =========================
# CONFIGURATION
# =========================

CHUNK_FOLDER = "chunks"
CLEAN_FOLDER = "cleaned_chunks"
WINDOW_FOLDER = "windows"

ALIGN_RATE = "1s"

WINDOW_SIZE = 30
STEP_SIZE = 10

TARGET_COL = "ROP"

os.makedirs(CLEAN_FOLDER, exist_ok=True)
os.makedirs(WINDOW_FOLDER, exist_ok=True)

# =========================
# DATA ALIGNMENT
# =========================

def align_data(df):

    if "time" not in df.columns:
        raise ValueError("ستون time در داده وجود ندارد")

    df["time"] = pd.to_datetime(df["time"])

    df = df.set_index("time")

    numeric_cols = df.select_dtypes(include=["number"]).columns

    df_numeric = df[numeric_cols]

    df_resampled = df_numeric.resample(ALIGN_RATE).mean()

    df_resampled = df_resampled.ffill().bfill()

    df_resampled = df_resampled.reset_index()

    return df_resampled


# =========================
# WINDOW CREATION
# =========================

def create_windows(df, features, target):

    data = df[features].values.astype(np.float32)
    target_data = df[target].values.astype(np.float32)

    X = []
    y = []

    total_rows = len(df)

    for i in range(0, total_rows - WINDOW_SIZE, STEP_SIZE):

        window = data[i:i + WINDOW_SIZE]
        label = target_data[i + WINDOW_SIZE]

        X.append(window)
        y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    return X, y


# =========================
# PROCESS SINGLE FILE
# =========================

def process_chunk(file_name):

    file_path = os.path.join(CHUNK_FOLDER, file_name)

    print(f"\nProcessing: {file_name}")

    df = pd.read_csv(file_path)

    df = align_data(df)

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    if TARGET_COL not in numeric_cols:
        raise ValueError(f"{TARGET_COL} در فایل {file_name} پیدا نشد")

    features = [c for c in numeric_cols if c != TARGET_COL]

    scaler = StandardScaler()

    df[features] = scaler.fit_transform(df[features])

    X, y = create_windows(df, features, TARGET_COL)

    base_name = file_name.replace(".csv", "")

    window_file = os.path.join(
        WINDOW_FOLDER,
        f"windows_{base_name}.npz"
    )

    np.savez_compressed(
        window_file,
        X=X,
        y=y
    )

    clean_file = os.path.join(
        CLEAN_FOLDER,
        file_name
    )

    df.to_csv(clean_file, index=False)

    print("Windows shape:", X.shape)
    print("Saved:", window_file)


# =========================
# MAIN PIPELINE
# =========================

def main():

    files = sorted([
        f for f in os.listdir(CHUNK_FOLDER)
        if f.endswith(".csv")
    ])

    print("Total chunks:", len(files))

    for f in files:

        try:

            process_chunk(f)

        except Exception as e:

            print("Error processing", f)
            print(e)

    print("\n✅ Preprocessing Finished")


# =========================

if __name__ == "__main__":
    main()

