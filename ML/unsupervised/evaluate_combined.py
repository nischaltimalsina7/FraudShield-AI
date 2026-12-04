import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)


# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "transactions_clean.parquet"

ISO_PATH = ROOT / "models" / "isolation_forest_payment.joblib"
KMEANS_PATH = ROOT / "models" / "minibatch_kmeans.joblib"

RESULTS_PATH = ROOT / "results" / "combined_anomaly_metrics.json"

BATCH_SIZE = 25000

TRAIN_END = pd.Timestamp("2018-01-01")
VAL_END = pd.Timestamp("2019-01-01")


# Load both trained models
iso_bundle = joblib.load(ISO_PATH)
km_bundle = joblib.load(KMEANS_PATH)

iso_model = iso_bundle["model"]
iso_features = iso_bundle["features"]
iso_threshold = iso_bundle["threshold"]

km_model = km_bundle["model"]
km_preprocessor = km_bundle["preprocessor"]
km_features = km_bundle["features"]
km_threshold = km_bundle["threshold"]


# Required dataset columns
COLUMNS = list(
    dict.fromkeys(
        list(iso_features)
        + list(km_features)
        + ["date", "is_fraud"]
    )
)


# Generate predictions from both models in batches
def collect_predictions(split):

    labels = []
    iso_predictions = []
    km_predictions = []

    parquet = pq.ParquetFile(DATA_PATH)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS,
    ):

        df = batch.to_pandas()

        # Select the requested chronological period
        if split == "validation":
            df = df.loc[
                (df["date"] >= TRAIN_END)
                & (df["date"] < VAL_END)
            ]

        elif split == "test":
            df = df.loc[df["date"] >= VAL_END]

        else:
            raise ValueError("Invalid split")

        if df.empty:
            continue

        # Isolation Forest anomaly prediction
        iso_scores = -iso_model.score_samples(
            df[iso_features]
        )

        iso_flags = iso_scores >= iso_threshold

        # K-Means distance-based prediction
        transformed = km_preprocessor.transform(
            df[km_features]
        ).astype(np.float32)

        distances = km_model.transform(transformed)

        km_scores = distances.min(axis=1)

        km_flags = km_scores >= km_threshold

        labels.append(
            df["is_fraud"].to_numpy(dtype=np.int8)
        )

        iso_predictions.append(iso_flags)
        km_predictions.append(km_flags)

    return (
        np.concatenate(labels),
        np.concatenate(iso_predictions),
        np.concatenate(km_predictions),
    )


# Calculate classification performance
def evaluate(name, labels, predictions):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                labels, predictions, zero_division=0
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    print(f"\n{name}")
    print("-" * 45)

    print(f"Accuracy:  {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall:    {metrics['recall']:.2%}")
    print(f"F1 Score:  {metrics['f1_score']:.2%}")

    print(f"Fraud detected: {tp:,}")
    print(f"Missed fraud:   {fn:,}")
    print(f"False alarms:   {fp:,}")

    return metrics


# Compare standalone and combined strategies
def evaluate_split(split):

    print(f"\n{'=' * 50}")
    print(f"{split.upper()} RESULTS")
    print("=" * 50)

    labels, iso_flags, km_flags = collect_predictions(split)

    print(f"Transactions: {len(labels):,}")
    print(f"Actual fraud: {labels.sum():,}")

    # Either model detects an anomaly
    or_flags = iso_flags | km_flags

    # Both models detect an anomaly
    and_flags = iso_flags & km_flags

    results = {
        "isolation_forest": evaluate(
            "Isolation Forest", labels, iso_flags
        ),
        "minibatch_kmeans": evaluate(
            "MiniBatch K-Means", labels, km_flags
        ),
        "combined_or": evaluate(
            "Combined OR", labels, or_flags
        ),
        "combined_and": evaluate(
            "Combined AND", labels, and_flags
        ),
    }

    # Measure complementary fraud detection
    actual_fraud = labels == 1

    overlap = {
        "both_detected": int(
            (actual_fraud & iso_flags & km_flags).sum()
        ),
        "isolation_only": int(
            (actual_fraud & iso_flags & ~km_flags).sum()
        ),
        "kmeans_only": int(
            (actual_fraud & ~iso_flags & km_flags).sum()
        ),
        "both_missed": int(
            (actual_fraud & ~iso_flags & ~km_flags).sum()
        ),
    }

    print("\nFraud Detection Overlap")
    print("-" * 45)

    for name, count in overlap.items():
        print(f"{name}: {count:,}")

    results["overlap"] = overlap

    return results


# Evaluate both chronological periods
def main():

    print("FraudShield AI - Combined Anomaly Detection")

    print(f"Isolation threshold: {iso_threshold:.6f}")
    print(f"K-Means threshold:   {km_threshold:.6f}")

    validation = evaluate_split("validation")

    # Select highest precision with at least 70% recall
    candidates = [
        name
        for name in [
            "isolation_forest",
            "minibatch_kmeans",
            "combined_or",
            "combined_and",
        ]
        if validation[name]["recall"] >= 0.70
    ]

    selected = (
        max(
            candidates,
            key=lambda name: validation[name]["precision"],
        )
        if candidates
        else None
    )

    print(f"\nValidation-selected strategy: {selected}")

    test = evaluate_split("test")

    results = {
        "isolation_threshold": float(iso_threshold),
        "kmeans_threshold": float(km_threshold),
        "selected_strategy": selected,
        "validation": validation,
        "test": test,
    }

    # Save results for the dashboard and presentation
    RESULTS_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(RESULTS_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()