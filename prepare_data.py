"""
FraudShield AI - Prepare Data

Takes the cleaned data and splits it into train / validation / test sets
that EVERY model file will use, so all models are compared fairly.

    Input:  data/transactions_clean.parquet   (from clean_data.py)
    Output: data/splits/train.parquet
            data/splits/val.parquet
            data/splits/test.parquet
            data/splits/features.json         (which columns the models use)

Run from the project folder:
    python src/prepare_data.py

Model files load the splits like this:
    from prepare_data import load_split
    X_train, y_train, meta_train = load_split("train")
"""

import json
from pathlib import Path

import pandas as pd

# Locate the dataset relative to the project folder
DATA_DIR = Path(__file__).resolve().parent / "data"
CLEAN_FILE = DATA_DIR / "transactions_clean.parquet"
SPLIT_DIR = DATA_DIR / "splits"

# Time-based split: train on the past, test on the "future".
# Check the counts printed by show_years() and adjust if needed.
TRAIN_END = "2018-01-01"   # train = everything before this date
VAL_END = "2019-01-01"     # validation = TRAIN_END up to this date, test = after

TARGET = "is_fraud"

# Kept in the files (for looking things up and for the demo) but NEVER given to a model.
# IDs would let the model memorize customers instead of learning fraud patterns.
META_COLS = ["id", "date", "client_id", "card_id", "merchant_id"]

# Columns that are labels/codes, not real numbers.
# mcc is a number like 5812, but 5812 is not "bigger" than 5411 - it is a category.
CATEGORICAL_COLS = ["use_chip", "merchant_state", "mcc", "card_brand", "card_type", "gender"]

# Not used as features (duplicates of another column)
EXTRA_DROP = ["mcc_description"]


# ---------------------------------------------------------------------------
# Step 1: Load and look at the date range
# ---------------------------------------------------------------------------
def load_clean():
    df = pd.read_parquet(CLEAN_FILE)
    df = df.drop(columns=[c for c in EXTRA_DROP if c in df.columns])
    return df.sort_values("date").reset_index(drop=True)


def show_years(df):
    """Print transactions and fraud cases per year so you can pick the cutoffs."""
    by_year = df.groupby(df["date"].dt.year)[TARGET].agg(transactions="count", fraud="sum")
    by_year["fraud_rate"] = (by_year["fraud"] / by_year["transactions"]).map("{:.3%}".format)
    print(by_year.to_string())


# ---------------------------------------------------------------------------
# Step 2: Split by date
# ---------------------------------------------------------------------------
def split_by_date(df):
    train = df[df["date"] < TRAIN_END].copy()
    val = df[(df["date"] >= TRAIN_END) & (df["date"] < VAL_END)].copy()
    test = df[df["date"] >= VAL_END].copy()
    assert len(train) + len(val) + len(test) == len(df)
    return train, val, test


# ---------------------------------------------------------------------------
# Step 3: Features that must be learned from TRAIN ONLY
# ---------------------------------------------------------------------------
def add_usual_state(train, val, test):
    """Recompute 'away_from_usual_state' using only the training data.

    clean_data.py used ALL transactions to find each customer's usual state,
    which lets information from the future leak into training. Here we find
    the usual state from the training period only and apply it to all splits.
    """
    in_person = train[train["is_online"] == 0]
    usual_state = in_person.groupby("client_id")["merchant_state"].agg(
        lambda s: s.value_counts().idxmax()
    )

    for part in (train, val, test):
        usual = part["client_id"].map(usual_state).astype("object")
        known = usual.notna()   # customers never seen in training -> not flagged
        part["away_from_usual_state"] = (
                (part["is_online"] == 0)
                & known
                & (part["merchant_state"].astype("object") != usual)
        ).astype("int8")
    return train, val, test


def align_categories(train, val, test):
    """Give every split the same category list, taken from TRAIN.

    If the test set has a value the training set never saw (e.g. a new
    country), it becomes 'OTHER'. Without this, one-hot encoding would give
    the splits different columns and the models would crash or mislead.
    """
    for col in CATEGORICAL_COLS:
        train_values = sorted(train[col].astype(str).unique())
        categories = train_values + (["OTHER"] if "OTHER" not in train_values else [])
        for part in (train, val, test):
            values = part[col].astype(str)
            values = values.where(values.isin(train_values), "OTHER")
            part[col] = pd.Categorical(values, categories=categories)
    return train, val, test


# ---------------------------------------------------------------------------
# Step 4: Decide which columns are features
# ---------------------------------------------------------------------------
def get_feature_lists(train):
    not_features = set(META_COLS) | {TARGET}
    categorical = [c for c in CATEGORICAL_COLS if c in train.columns]
    numeric = [c for c in train.columns if c not in not_features and c not in categorical]
    return {"target": TARGET, "meta": META_COLS, "categorical": categorical, "numeric": numeric}


# ---------------------------------------------------------------------------
# Step 5: Check and save
# ---------------------------------------------------------------------------
def check(train, val, test, features):
    print(f"\n{'split':<6} {'rows':>12} {'fraud':>8} {'fraud rate':>11}   date range")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:<6} {len(part):>12,} {part[TARGET].sum():>8,} {part[TARGET].mean():>11.3%}   "
              f"{part['date'].min():%Y-%m-%d} to {part['date'].max():%Y-%m-%d}")
        assert part[TARGET].sum() > 0, f"No fraud cases in {name} - change the cutoff dates!"

    # No transaction should be in two splits
    assert not set(train["id"]) & set(test["id"]), "Train and test overlap!"
    # Split must go forward in time
    assert train["date"].max() < val["date"].min() <= val["date"].max() < test["date"].min()

    print(f"\n{len(features['numeric'])} numeric features: {features['numeric']}")
    print(f"{len(features['categorical'])} categorical features: {features['categorical']}")


def save(train, val, test, features):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(SPLIT_DIR / "train.parquet", index=False)
    val.to_parquet(SPLIT_DIR / "val.parquet", index=False)
    test.to_parquet(SPLIT_DIR / "test.parquet", index=False)
    with open(SPLIT_DIR / "features.json", "w") as f:
        json.dump(features, f, indent=2)
    print(f"\nSaved splits to {SPLIT_DIR}/")


# ---------------------------------------------------------------------------
# Helper used by every model file
# ---------------------------------------------------------------------------
def load_split(name):
    """Load 'train', 'val' or 'test'. Returns (X, y, meta).

    X    = feature columns only (what the model sees)
    y    = is_fraud (0/1)
    meta = id, date, amount, etc. (for results and the demo, never for training)
    """
    with open(SPLIT_DIR / "features.json") as f:
        features = json.load(f)
    df = pd.read_parquet(SPLIT_DIR / f"{name}.parquet")
    X = df[features["numeric"] + features["categorical"]]
    y = df[features["target"]]
    meta = df[features["meta"] + ["amount", "merchant_state", "use_chip"]]
    return X, y, meta


def main():
    print("Loading clean data...")
    df = load_clean()
    show_years(df)

    print("\nSplitting by date...")
    train, val, test = split_by_date(df)
    del df

    print("Building train-only features...")
    train, val, test = add_usual_state(train, val, test)
    train, val, test = align_categories(train, val, test)

    features = get_feature_lists(train)
    check(train, val, test, features)
    save(train, val, test, features)
    print("Done!")


if __name__ == "__main__":
    main()
