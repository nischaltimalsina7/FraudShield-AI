import gc
import sys
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import advanced
from backend.unified import (
    predict_isolation,
    predict_kmeans
)

SPLIT_DIR = ROOT / "data" / "splits"
OUTPUT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

BATCH_SIZE = 4096


# Collect six individual model predictions
def collect_predictions(split, state, isolation, kmeans):

    print(f"\nLoading {split} dataset...")

    df = pd.read_parquet(
        SPLIT_DIR / f"{split}.parquet"
    )

    if not df["id"].is_unique:
        raise RuntimeError("Duplicate transaction IDs")

    print(f"Transactions: {len(df):,}")
    print(f"Fraud cases: {df['is_fraud'].sum():,}")

    models = state["models"]
    output = []
    start = time.time()

    for offset in range(0, len(df), BATCH_SIZE):

        batch = df.iloc[offset:offset + BATCH_SIZE]

        X = batch[state["columns"]]

        result = pd.DataFrame({
            "transaction_id": batch["id"].to_numpy(),
            "is_fraud": batch["is_fraud"].to_numpy(),
            "amount": batch["amount"].to_numpy()
        })

        # Supervised models
        result["logistic"] = (
            models["logistic"].predict_proba(X)[:, 1]
        )

        result["lightgbm"] = (
            models["lightgbm"].predict_proba(X)[:, 1]
        )

        result["random_forest"] = (
            advanced._score_random_forest(
                models["random_forest"], X
            )
        )

        # Transformer model
        result["transformer"] = (
            advanced._score_transformer(
                models["transformer"], X
            )
        )

        # Original unsupervised models
        result["isolation_forest"] = predict_isolation(
            batch, isolation
        )

        result["minibatch_kmeans"] = predict_kmeans(
            batch, kmeans
        )

        output.append(result)

        processed = min(
            offset + BATCH_SIZE, len(df)
        )

        if (
            processed % 50_000 < BATCH_SIZE
            or processed == len(df)
        ):

            elapsed = (time.time() - start) / 60

            print(
                f"Processed: {processed:,}/{len(df):,}"
                f" | {elapsed:.2f} minutes",
                flush=True
            )

    predictions = pd.concat(
        output, ignore_index=True
    )

    # Validate model scores
    score_columns = [
        "logistic",
        "lightgbm",
        "random_forest",
        "transformer",
        "isolation_forest",
        "minibatch_kmeans"
    ]

    if not np.isfinite(
        predictions[score_columns].to_numpy()
    ).all():
        raise RuntimeError("Invalid model scores")

    # Save prediction results
    path = (
        OUTPUT_DIR
        / f"unified_{split}_predictions.parquet"
    )

    predictions.to_parquet(path, index=False)

    print(f"\nSaved: {path}")
    print(f"Transactions: {len(predictions):,}")
    print("Individual models: 6")

    del df, output, predictions
    gc.collect()


# Main execution
def main():

    start = time.time()

    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("FraudShield AI - Unified Six-Model System")
    print("=" * 60)

    print("\nLoading trained models...")

    state = advanced._load()

    isolation = joblib.load(
        MODEL_DIR / "isolation_forest_payment.joblib"
    )

    kmeans = joblib.load(
        MODEL_DIR / "minibatch_kmeans.joblib"
    )

    print("All selected models loaded.")

    collect_predictions(
        "val", state, isolation, kmeans
    )

    collect_predictions(
        "test", state, isolation, kmeans
    )

    print("\n" + "=" * 60)
    print("PREDICTION COLLECTION COMPLETE")
    print("=" * 60)

    print(
        f"Total runtime: "
        f"{(time.time() - start) / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()