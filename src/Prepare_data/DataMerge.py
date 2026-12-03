from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "Data"

transactions = pd.read_csv(DATA_DIR / "transactions_data.csv")
cards = pd.read_csv(DATA_DIR / "cards_data.csv")
users = pd.read_csv(DATA_DIR / "users_data.csv")

merged = transactions.merge(
    cards, left_on="card_id", right_on="id", how = "left", suffixes=("", "_card")
)
merged = merged.merge(
    users, left_on="client_id", right_on="id", how="left", suffixes=("", "_users")
)
merged.to_csv(DATA_DIR / "fraud_dataset_merged.csv", index=False)