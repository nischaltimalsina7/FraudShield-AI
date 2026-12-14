import json
import sys
import threading

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODEL_DIR = SRC / "models"
SPLIT_DIR = ROOT / "data" / "splits"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


_lock = threading.Lock()
_state = None


# Load test dataset
def _load_test_split():

    with open(SPLIT_DIR / "features.json") as file:
        features = json.load(file)

    columns = features["numeric"] + features["categorical"]

    df = pd.read_parquet(SPLIT_DIR / "test.parquet")
    df = df.set_index("id", drop=False)

    return df, columns


# Load Transformer
def _load_transformer():

    import torch
    from train_transformer import TabularTransformer

    ckpt = torch.load(
        MODEL_DIR / "transformer.pt",
        map_location="cpu"
    )

    p = ckpt["params"]

    model = TabularTransformer(
        ckpt["n_numeric"],
        ckpt["cardinalities"],
        p["d_model"],
        p["n_layers"],
        p["n_heads"],
        p["ff_mult"],
        p["dropout"]
    )

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    prep = joblib.load(
        MODEL_DIR / "transformer_preprocessor.joblib"
    )

    return model, prep


# Load required models
def _load():

    global _state

    with _lock:

        if _state is not None:
            return _state

        required_files = [
            "logistic.joblib",
            "lightgbm.joblib",
            "random_forest.joblib",
            "transformer.pt",
            "transformer_preprocessor.joblib"
        ]

        missing = [
            name for name in required_files
            if not (MODEL_DIR / name).exists()
        ]

        if missing:
            raise RuntimeError(
                "Missing model files: " + ", ".join(missing)
            )

        test, columns = _load_test_split()

        models = {
            "logistic": joblib.load(
                MODEL_DIR / "logistic.joblib"
            ),

            "lightgbm": joblib.load(
                MODEL_DIR / "lightgbm.joblib"
            ),

            "random_forest": joblib.load(
                MODEL_DIR / "random_forest.joblib"
            ),

            "transformer": _load_transformer()
        }

        _state = {
            "test": test,
            "columns": columns,
            "models": models
        }

        return _state


# Transformer prediction
def _score_transformer(model_and_prep, X):

    import torch

    model, prep = model_and_prep

    x_num = prep["quantile"].transform(
        X[prep["numeric_cols"]].astype("float32")
    ).astype("float32")

    x_cat = np.stack(
        [
            X[c].cat.codes.to_numpy() + 1
            for c in prep["categorical_cols"]
        ],
        axis=1
    )

    with torch.no_grad():

        logits = model(
            torch.from_numpy(x_num),
            torch.from_numpy(x_cat.astype("int64"))
        )

    return torch.sigmoid(logits).numpy().astype("float64")


# Random Forest prediction
def _score_random_forest(model, X):

    from train_random_forest import encode

    return model.predict_proba(
        encode(X, model.category_rates_)
    )[:, 1]


# Retrieve transaction
def test_transaction(transaction_id: int):

    state = _load()
    test = state["test"]

    if transaction_id not in test.index:
        raise ValueError(
            f"Transaction {transaction_id} not found"
        )

    return test.loc[transaction_id]


# Transaction display fields
TRANSACTION_FIELDS = [
    "amount",
    "hour",
    "day_of_week",
    "month",
    "is_foreign",
    "is_refund",
    "card_expired",
    "has_chip",
    "card_type",
    "card_brand",
    "mcc",
    "use_chip",
    "merchant_state",
    "current_age",
    "yearly_income",
    "total_debt",
    "credit_score",
    "num_credit_cards"
]

_TEXT_FIELDS = {
    "card_type",
    "card_brand",
    "use_chip",
    "merchant_state"
}


# Extract transaction details
def transaction_fields(transaction_id: int):

    row = test_transaction(transaction_id)
    out = {}

    for field in TRANSACTION_FIELDS:

        value = row[field]

        if field in _TEXT_FIELDS:
            out[field] = str(value)

        elif field == "mcc":
            out[field] = (
                int(str(value))
                if str(value).isdigit()
                else 0
            )

        elif field in (
            "amount",
            "current_age",
            "yearly_income",
            "total_debt",
            "credit_score"
        ):
            out[field] = float(value)

        else:
            out[field] = int(value)

    info = {
        "transaction_id": int(transaction_id),
        "date": str(row["date"]),
        "is_fraud": int(row["is_fraud"])
    }

    return out, info


# Select random transaction
def random_test_id(fraud: bool, seed=None):

    state = _load()
    test = state["test"]

    pool = test.index[
        test["is_fraud"].to_numpy() == int(fraud)
    ]

    rng = np.random.default_rng(seed)

    return int(pool[rng.integers(len(pool))])