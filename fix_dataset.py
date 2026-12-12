from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("Data")
SOURCE = DATA / "transactions_clean_backup.parquet"
OUTPUT = DATA / "transactions_clean_fixed.parquet"

# Load original cleaned data
print("Loading original dataset...", flush=True)
df = pd.read_parquet(SOURCE)

# Sort transactions by card and date
print("Sorting transactions...", flush=True)
df = df.sort_values(["card_id", "date"]).reset_index(drop=True)
g = df.groupby("card_id")

# Transaction history
print("Calculating transaction history...", flush=True)

df["seconds_since_last_txn"] = (
    g["date"].diff().dt.total_seconds()
    .fillna(-1).astype("float32")
)

prev_count = g.cumcount()

df["card_txn_count_so_far"] = prev_count.astype("int32")

prev_avg = (
    (g["amount"].cumsum() - df["amount"])
    / prev_count.replace(0, np.nan)
)

df["amount_minus_card_avg"] = (
    (df["amount"] - prev_avg)
    .fillna(0).astype("float32")
)

prev_max = (
    g["amount"].cummax()
    .groupby(df["card_id"]).shift()
)

df["amount_above_card_max"] = (
    df["amount"] > prev_max
).astype("int8")

# Merchant history
print("Calculating merchant features...", flush=True)

df["new_merchant_for_card"] = (
    df.groupby(["card_id", "merchant_id"]).cumcount() == 0
).astype("int8")

df["new_mcc_for_card"] = (
    df.groupby(["card_id", "mcc"]).cumcount() == 0
).astype("int8")

df["new_state_for_card"] = (
    (df.groupby(["card_id", "merchant_state"]).cumcount() == 0)
    & (df["is_online"] == 0)
).astype("int8")

# Rolling transaction activity
print("Calculating rolling features...", flush=True)

rolled = df[
    ["date", "card_id", "amount", "has_error"]
].set_index("date").groupby("card_id")

df["txns_last_1h"] = (
    rolled["amount"].rolling("1h").count().to_numpy() - 1
).astype("int16")

df["txns_last_24h"] = (
    rolled["amount"].rolling("24h").count().to_numpy() - 1
).astype("int16")

df["amount_last_24h"] = (
    rolled["amount"].rolling("24h").sum().to_numpy()
    - df["amount"].to_numpy()
).astype("float32")

df["errors_last_24h"] = (
    rolled["has_error"].rolling("24h").sum().to_numpy()
    - df["has_error"].to_numpy()
).astype("int16")

del rolled, g, prev_count, prev_avg, prev_max

# Combined features
df["is_night"] = df["hour"].between(0, 5).astype("int8")

df["online_x_amount"] = (
    df["is_online"] * df["amount"]
).astype("float32")

df["night_x_online"] = (
    df["is_night"] * df["is_online"]
).astype("int8")

# Save corrected dataset
print("Saving corrected dataset...", flush=True)

df = df.sort_values("date").reset_index(drop=True)
df.to_parquet(OUTPUT, index=False)

print("\nDataset completed!")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Fraud cases: {df['is_fraud'].sum():,}")
print(f"Duplicate IDs: {df['id'].duplicated().sum()}")
print(f"Saved to: {OUTPUT}")