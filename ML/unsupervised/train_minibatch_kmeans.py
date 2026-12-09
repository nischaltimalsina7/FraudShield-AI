import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
)


# Project paths
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "transactions_clean.parquet"
MODEL_PATH = ROOT / "models" / "minibatch_kmeans.joblib"
RESULTS_PATH = ROOT / "results" / "minibatch_kmeans_metrics.json"


# Training configuration
RANDOM_STATE = 42
BATCH_SIZE = 25000
TRAIN_SAMPLE = 300000
CLUSTER_OPTIONS = [16, 32]
TARGET_RECALL = 0.70

TRAIN_END = pd.Timestamp("2018-01-01")
VAL_END = pd.Timestamp("2019-01-01")


# Transaction features
NUMERIC_FEATURES = [
    "amount",
    "hour",
    "day_of_week",
    "is_foreign",
    "is_refund",
    "card_expired",
]

CATEGORICAL_FEATURES = [
    "card_type",
    "mcc",
    "use_chip",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
COLUMNS = FEATURES + ["date", "is_fraud"]


# Read only the required columns in small batches
def read_batches():
    parquet = pq.ParquetFile(DATA_PATH)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS,
    ):
        yield batch.to_pandas()


# Count transactions in each chronological period
def count_splits():
    train_count = 0
    val_count = 0
    test_count = 0

    for df in read_batches():
        train_count += int((df["date"] < TRAIN_END).sum())

        val_count += int(
            (
                (df["date"] >= TRAIN_END)
                & (df["date"] < VAL_END)
            ).sum()
        )

        test_count += int(
            (df["date"] >= VAL_END).sum()
        )

    return train_count, val_count, test_count


# Select random training rows without loading the full dataset
def load_training_sample(train_count):
    rng = np.random.default_rng(RANDOM_STATE)

    positions = np.sort(
        rng.choice(
            train_count,
            size=min(TRAIN_SAMPLE, train_count),
            replace=False,
        )
    )

    samples = []
    offset = 0

    for df in read_batches():
        train = df.loc[
            df["date"] < TRAIN_END, FEATURES
        ]

        end = offset + len(train)

        left = np.searchsorted(positions, offset)
        right = np.searchsorted(positions, end)

        local_positions = positions[left:right] - offset

        if len(local_positions):
            samples.append(
                train.iloc[local_positions].copy()
            )

        offset = end

        if offset >= train_count:
            break

    return pd.concat(samples, ignore_index=True)


# Scale numerical values and encode categories
def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    dtype=np.float32,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        sparse_threshold=1.0,
    )


# Calculate distance to the nearest cluster center
def calculate_scores(model, transformed):
    distances = model.transform(transformed)
    return distances.min(axis=1)


# Evaluate a dataset period without loading all rows
def score_split(model, preprocessor, split):
    all_scores = []
    all_labels = []

    for df in read_batches():

        if split == "validation":
            mask = (
                (df["date"] >= TRAIN_END)
                & (df["date"] < VAL_END)
            )

        elif split == "test":
            mask = df["date"] >= VAL_END

        else:
            raise ValueError("Unknown dataset split")

        part = df.loc[mask]

        if part.empty:
            continue

        transformed = preprocessor.transform(
            part[FEATURES]
        ).astype(np.float32)

        scores = calculate_scores(model, transformed)

        all_scores.append(scores)
        all_labels.append(
            part["is_fraud"].to_numpy(dtype=np.int8)
        )

    return (
        np.concatenate(all_labels),
        np.concatenate(all_scores),
    )


# Select the highest-precision threshold meeting target recall
def select_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(
        labels, scores
    )

    valid = np.where(
        recall[:-1] >= TARGET_RECALL
    )[0]

    if len(valid) == 0:
        raise RuntimeError("No valid threshold found")

    best_index = valid[
        np.argmax(precision[:-1][valid])
    ]

    return (
        float(thresholds[best_index]),
        float(precision[best_index]),
        float(recall[best_index]),
    )


# Main training and evaluation process
def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - MiniBatch K-Means")
    print("=" * 50)

    print("\nCounting dataset splits...")

    train_count, val_count, test_count = count_splits()

    print(f"Training:   {train_count:,}")
    print(f"Validation: {val_count:,}")
    print(f"Testing:    {test_count:,}")

    print("\nLoading training sample...")

    X_train = load_training_sample(train_count)

    print(f"Training sample: {X_train.shape}")

    print("\nPreparing features...")

    preprocessor = build_preprocessor()

    X_transformed = preprocessor.fit_transform(
        X_train
    ).astype(np.float32)

    del X_train
    gc.collect()

    best_model = None
    best_ap = -1
    best_clusters = None
    best_threshold = None
    best_validation = None

    # Compare a small number of cluster configurations
    for clusters in CLUSTER_OPTIONS:

        print(f"\nTraining with {clusters} clusters...")

        model = MiniBatchKMeans(
            n_clusters=clusters,
            batch_size=2048,
            max_iter=100,
            n_init=3,
            random_state=RANDOM_STATE,
        )

        model.fit(X_transformed)

        print("Evaluating validation data...")

        labels, scores = score_split(
            model,
            preprocessor,
            "validation",
        )

        ap = average_precision_score(labels, scores)
        auc = roc_auc_score(labels, scores)

        threshold, precision, recall = select_threshold(
            labels, scores
        )

        print(f"Validation ROC-AUC: {auc:.4f}")
        print(f"Average Precision: {ap:.4f}")
        print(f"Threshold: {threshold:.6f}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")

        # Select the model using validation performance
        if ap > best_ap:
            best_model = model
            best_ap = ap
            best_clusters = clusters
            best_threshold = threshold

            best_validation = {
                "roc_auc": float(auc),
                "average_precision": float(ap),
                "precision": precision,
                "recall": recall,
            }

        del labels, scores
        gc.collect()

    del X_transformed
    gc.collect()

    print("\nSelected model")
    print(f"Clusters: {best_clusters}")
    print(f"Threshold: {best_threshold:.6f}")

    # Evaluate the selected model on the test period
    print("\nEvaluating full test dataset...")

    y_test, test_scores = score_split(
        best_model,
        preprocessor,
        "test",
    )

    predictions = (
        test_scores >= best_threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        output_dict=True,
        zero_division=0,
    )

    test_auc = roc_auc_score(y_test, test_scores)
    test_ap = average_precision_score(
        y_test, test_scores
    )

    print("\nFinal Testing Results")
    print("=" * 50)

    print(f"Total transactions: {len(y_test):,}")
    print(f"Fraud cases: {y_test.sum():,}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            digits=4,
            zero_division=0,
        )
    )

    print(f"ROC-AUC: {test_auc:.4f}")
    print(f"Average Precision: {test_ap:.4f}")

    # Save the trained model and preprocessing pipeline
    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(
        {
            "model": best_model,
            "preprocessor": preprocessor,
            "features": FEATURES,
            "threshold": best_threshold,
            "n_clusters": best_clusters,
        },
        MODEL_PATH,
    )

    # Save evaluation results for comparison and presentation
    elapsed = time.perf_counter() - start_time

    results = {
        "model": "MiniBatch K-Means",
        "n_clusters": best_clusters,
        "training_sample": min(TRAIN_SAMPLE, train_count),
        "threshold": best_threshold,
        "validation": best_validation,
        "test": {
            "transactions": int(len(y_test)),
            "fraud_cases": int(y_test.sum()),
            "roc_auc": float(test_auc),
            "average_precision": float(test_ap),
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "f1_score": report["1"]["f1-score"],
            "accuracy": report["accuracy"],
            "confusion_matrix": matrix.tolist(),
        },
        "total_runtime_seconds": elapsed,
    }

    RESULTS_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(RESULTS_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nModel saved: {MODEL_PATH}")
    print(f"Results saved: {RESULTS_PATH}")
    print(f"Total runtime: {elapsed / 60:.2f} minutes")


if __name__ == "__main__":
    main()