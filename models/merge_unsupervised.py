import numpy as np
import pandas as pd

WINDOW = 30
STRIDE = 10

csv = pd.read_csv("data/drilling_data.csv")
unsup = pd.read_csv("data/unsupervised/unsup_features.csv")

print("csv rows:", len(csv))
print("unsup rows:", len(unsup))

# center index for each window
center_index = np.arange(len(unsup)) * STRIDE + WINDOW // 2
center_index = center_index[center_index < len(csv)]

# align lengths
unsup = unsup.iloc[:len(center_index)].reset_index(drop=True)

# create empty dataframe with same columns
unsup_full = pd.DataFrame(
    np.nan,
    index=csv.index,
    columns=unsup.columns
)

# assign values
unsup_full.iloc[center_index] = unsup.values

# fill gaps
unsup_full = unsup_full.ffill().bfill()

# merge
enriched = pd.concat([csv, unsup_full], axis=1)

# save
out_path = "data/drilling_data_enriched.csv"
enriched.to_csv(out_path, index=False)

print(f"saved: {out_path}")
print(enriched.head())

