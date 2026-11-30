import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "Data"
OUTPUT_FILE = DATA_DIR / "transactions_clean.parquet"
SAMPLE_FILE = DATA_DIR / "transactions_clean_sample.parquet"


# ---------------------------------------------------------------------------
# Step 1: Load
# ---------------------------------------------------------------------------
def load_labels():
    """Load fraud labels: {transaction_id: 'Yes'/'No'} -> Series of 1/0."""
    with open(DATA_DIR / "train_fraud_labels.json") as f:
        labels = json.load(f)["target"]
    labels = pd.Series(labels, name="is_fraud")
    labels.index = labels.index.astype("int64")
    return labels.map({"Yes": 1, "No": 0}).astype("int8")


def load_transactions(labels):
    """Read the big transactions file in chunks and keep only labeled rows.

    Reading 1 million rows at a time means we never hold all 13 million
    rows in memory at once.
    """
    chunks = []
    for chunk in pd.read_csv(DATA_DIR / "transactions_data.csv", chunksize=1_000_000):
        chunk = chunk[chunk["id"].isin(labels.index)]
        chunks.append(chunk)
        print(f"  read chunk, kept {len(chunk):,} labeled rows")
    tx = pd.concat(chunks, ignore_index=True)
    tx["is_fraud"] = tx["id"].map(labels)
    return tx


# ---------------------------------------------------------------------------
# Step 2: Merge
# ---------------------------------------------------------------------------
def merge_tables(tx, cards, users):
    """Join cards and users onto each transaction."""
    cards = cards.rename(columns={"id": "card_id"}).drop(columns=["client_id"])
    users = users.rename(columns={"id": "client_id"})

    rows_before = len(tx)
    df = (
        tx.merge(cards, on="card_id", how="left", validate="many_to_one")
          .merge(users, on="client_id", how="left", validate="many_to_one")
    )
    assert len(df) == rows_before, "Merge changed the number of rows!"
    return df


# ---------------------------------------------------------------------------
# Step 3: Fix data types
# ---------------------------------------------------------------------------
def money_to_float(col):
    """'$-77.00' -> -77.0"""
    return pd.to_numeric(
        col.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce"
    ).astype("float32")


def fix_types(df):
    for c in ["amount", "credit_limit", "per_capita_income", "yearly_income", "total_debt"]:
        df[c] = money_to_float(df[c])

    df["date"] = pd.to_datetime(df["date"])
    df["expires"] = pd.to_datetime(df["expires"], format="%m/%Y")
    df["acct_open_date"] = pd.to_datetime(df["acct_open_date"], format="%m/%Y")

    df["has_chip"] = (df["has_chip"].astype(str).str.upper() == "YES").astype("int8")
    return df


# ---------------------------------------------------------------------------
# Step 4: Missing values
# ---------------------------------------------------------------------------
def handle_missing(df):
    # Online purchases have no state or zip -> label them instead of leaving blanks
    df["is_online"] = (df["use_chip"] == "Online Transaction").astype("int8")
    df["merchant_state"] = df["merchant_state"].astype("object").fillna("ONLINE")
    df.loc[df["is_online"] == 1, "merchant_state"] = "ONLINE"

    # Blank errors = no error. One 0/1 column per error type.
    df["has_error"] = df["errors"].notna().astype("int8")
    err = df["errors"].astype("object").str.get_dummies(sep=",")
    err.columns = ["err_" + c.strip().lower().replace(" ", "_") for c in err.columns]
    err = err.T.groupby(level=0).max().T.astype("int8")
    df = pd.concat([df.drop(columns=["errors"]), err], axis=1)
    return df


# ---------------------------------------------------------------------------
# Step 5: New features
# ---------------------------------------------------------------------------
def add_features(df):
    # Time
    df["hour"] = df["date"].dt.hour.astype("int8")
    df["day_of_week"] = df["date"].dt.dayofweek.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")

    # Card / account
    df["account_age_years"] = ((df["date"] - df["acct_open_date"]).dt.days / 365.25).astype("float32")
    df["years_since_pin_change"] = (df["date"].dt.year - df["year_pin_last_changed"]).astype("int16")
    df["card_expired"] = (df["date"] > df["expires"]).astype("int8")

    # Amount
    df["is_refund"] = (df["amount"] < 0).astype("int8")
    df["amount_to_limit"] = np.where(
        df["credit_limit"] > 0, df["amount"] / df["credit_limit"], 0
    ).astype("float32")

    # Location: foreign country (US states are 2 letters) and outside the usual state
    df["is_foreign"] = (
        (df["merchant_state"].str.len() > 2) & (df["merchant_state"] != "ONLINE")
    ).astype("int8")

    in_person = df[df["is_online"] == 0]
    usual_state = in_person.groupby("client_id")["merchant_state"].agg(
        lambda s: s.value_counts().idxmax()
    )
    df["away_from_usual_state"] = (
        (df["is_online"] == 0) & (df["merchant_state"] != df["client_id"].map(usual_state))
    ).astype("int8")
    return df


# ---------------------------------------------------------------------------
# Step 6: Drop columns we should not use
# ---------------------------------------------------------------------------
def drop_columns(df):
    drop = [
        "card_number", "cvv",              # sensitive, random numbers
        "address",                         # free text; we have latitude/longitude
        "birth_year", "birth_month",       # same info as current_age
        "zip", "merchant_city",            # too many values; state + flags cover it
        "expires", "acct_open_date",       # already turned into features
    ]
    df = df.drop(columns=[c for c in drop if c in df.columns])

    constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constant:
        print("  dropping constant columns:", constant)
        df = df.drop(columns=constant)

    for c in ["use_chip", "merchant_state", "card_brand", "card_type", "gender"]:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


# ---------------------------------------------------------------------------
# Step 7: Checks + save
# ---------------------------------------------------------------------------
def check(df):
    dupes = df["id"].duplicated().sum()
    missing = df.isna().sum()
    missing = missing[missing > 0]

    print(f"  rows: {len(df):,}   columns: {df.shape[1]}")
    print(f"  duplicate transaction ids: {dupes}")
    print(f"  columns with missing values: {dict(missing) if len(missing) else 'none'}")
    print(f"  fraud cases: {df['is_fraud'].sum():,} ({df['is_fraud'].mean():.4%})")


def save(df):
    df = df.sort_values("date").reset_index(drop=True)
    df.to_parquet(OUTPUT_FILE, index=False)

    # Small file for quick experiments: all fraud + 200k normal transactions
    fraud = df[df["is_fraud"] == 1]
    normal = df[df["is_fraud"] == 0]
    normal = normal.sample(n=min(200_000, len(normal)), random_state=42)
    pd.concat([fraud, normal]).sort_values("date").to_parquet(SAMPLE_FILE, index=False)

    print(f"  saved {OUTPUT_FILE} and {SAMPLE_FILE}")


def main():
    print("Loading labels...")
    labels = load_labels()

    print("Loading transactions...")
    tx = load_transactions(labels)
    cards = pd.read_csv(DATA_DIR / "cards_data.csv")
    users = pd.read_csv(DATA_DIR / "users_data.csv")

    print("Merging...")
    df = merge_tables(tx, cards, users)
    del tx

    print("Cleaning...")
    df = df.drop_duplicates(subset="id")
    df = fix_types(df)
    df = handle_missing(df)
    df = add_features(df)
    df = drop_columns(df)

    print("Checking...")
    check(df)

    print("Saving...")
    save(df)
    print("Done!")


if __name__ == "__main__":
    main()
