import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.metrics import MAE


# -----------------------------
# تنظیمات
# -----------------------------
DATA_PATH = "data/drilling_data.csv"   # مسیر فایل داده
TARGET = "ROP"                         # ستون هدف
GROUP_ID = "well_id"                   # شناسه چاه
TIME_COL = "time_idx"                  # ستون زمان

MAX_ENCODER_LENGTH = 30
MAX_PREDICTION_LENGTH = 1
BATCH_SIZE = 128
MAX_EPOCHS = 20
LEARNING_RATE = 1e-3

MODEL_DIR = "results"
MODEL_PATH = os.path.join(MODEL_DIR, "tft_best.ckpt")


# -----------------------------
# بررسی GPU/CPU
# -----------------------------
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
device_name = "GPU" if torch.cuda.is_available() else "CPU"
print("Running on:", device_name)


# -----------------------------
# خواندن داده
# -----------------------------
print("\nLoading data...")
df = pd.read_csv(DATA_PATH)

print("Data shape:", df.shape)
print("Columns:", df.columns.tolist())


# -----------------------------
# پاکسازی اولیه
# -----------------------------
# حذف فاصله از نام ستون‌ها
df.columns = [c.strip() for c in df.columns]

# اطمینان از وجود ستون‌های مهم
required_cols = [GROUP_ID, TARGET]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in data!")

# اگر time_idx نداریم، بر اساس ترتیب هر چاه می‌سازیم
if TIME_COL not in df.columns:
    print(f"Column '{TIME_COL}' not found. Creating it automatically...")
    df[GROUP_ID] = df[GROUP_ID].astype(str)
    df = df.sort_values([GROUP_ID]).copy()
    df[TIME_COL] = df.groupby(GROUP_ID).cumcount()

# تبدیل group_id به string
df[GROUP_ID] = df[GROUP_ID].astype(str)

# حذف سطرهای دارای target خالی
df = df.dropna(subset=[TARGET]).copy()

# مرتب‌سازی
df = df.sort_values([GROUP_ID, TIME_COL]).reset_index(drop=True)

print("Cleaned data shape:", df.shape)


# -----------------------------
# تشخیص نوع ستون‌ها
# -----------------------------
exclude_cols = [GROUP_ID, TIME_COL, TARGET]

categorical_cols = []
real_cols = []

for col in df.columns:
    if col in exclude_cols:
        continue
    if df[col].dtype == "object":
        categorical_cols.append(col)
    else:
        real_cols.append(col)

# ستون‌های دسته‌ای را string کن
for col in categorical_cols:
    df[col] = df[col].astype(str)

print("\nCategorical columns:", categorical_cols)
print("Real columns:", real_cols)


# -----------------------------
# تقسیم train / validation
# -----------------------------
# آخرین 20 درصد زمانی هر چاه برای validation
train_parts = []
val_parts = []

for well_id, g in df.groupby(GROUP_ID):
    g = g.sort_values(TIME_COL)
    split_idx = int(len(g) * 0.8)

    # حداقل طول لازم
    min_needed = MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH + 1
    if len(g) < min_needed:
        continue

    train_g = g.iloc[:split_idx].copy()
    val_g = g.iloc[max(0, split_idx - MAX_ENCODER_LENGTH):].copy()

    if len(train_g) >= min_needed and len(val_g) >= min_needed:
        train_parts.append(train_g)
        val_parts.append(val_g)

if len(train_parts) == 0 or len(val_parts) == 0:
    raise ValueError("No valid wells found after train/validation split.")

train_df = pd.concat(train_parts).reset_index(drop=True)
val_df = pd.concat(val_parts).reset_index(drop=True)

print("\nTrain shape:", train_df.shape)
print("Validation shape:", val_df.shape)


# -----------------------------
# ساخت TimeSeriesDataSet
# -----------------------------
training = TimeSeriesDataSet(
    train_df,
    time_idx=TIME_COL,
    target=TARGET,
    group_ids=[GROUP_ID],

    min_encoder_length=MAX_ENCODER_LENGTH,
    max_encoder_length=MAX_ENCODER_LENGTH,
    min_prediction_length=MAX_PREDICTION_LENGTH,
    max_prediction_length=MAX_PREDICTION_LENGTH,

    static_categoricals=[GROUP_ID],
    time_varying_known_reals=[TIME_COL],
    time_varying_unknown_reals=[TARGET] + real_cols,
    time_varying_unknown_categoricals=categorical_cols,

    allow_missing_timesteps=True,
    add_relative_time_idx=True,
    add_target_scales=True,
    add_encoder_length=True,
)

validation = TimeSeriesDataSet.from_dataset(
    training,
    val_df,
    predict=False,
    stop_randomization=True
)

train_loader = training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
val_loader = validation.to_dataloader(train=False, batch_size=BATCH_SIZE, num_workers=0)

print("\nDataloaders ready.")


# -----------------------------
# Callbacks
# -----------------------------
early_stop_callback = EarlyStopping(
    monitor="val_loss",
    min_delta=1e-4,
    patience=5,
    verbose=True,
    mode="min"
)

checkpoint_callback = ModelCheckpoint(
    dirpath=MODEL_DIR,
    filename="tft_best",
    monitor="val_loss",
    mode="min",
    save_top_k=1
)


# -----------------------------
# ساخت مدل TFT
# -----------------------------
tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=LEARNING_RATE,
    hidden_size=32,
    attention_head_size=4,
    dropout=0.1,
    hidden_continuous_size=16,
    loss=MAE(),
    log_interval=100,
    reduce_on_plateau_patience=3,
)

print(f"\nNumber of parameters in network: {tft.size() / 1e3:.1f}k")


# -----------------------------
# Trainer
# -----------------------------
trainer = pl.Trainer(
    max_epochs=MAX_EPOCHS,
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    devices=1,
    gradient_clip_val=0.1,
    callbacks=[early_stop_callback, checkpoint_callback],
    enable_model_summary=True,
)

# -----------------------------
# آموزش
# -----------------------------
print("\nStarting training...")
trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

print("\nTraining finished.")
print("Best model path:", checkpoint_callback.best_model_path)
