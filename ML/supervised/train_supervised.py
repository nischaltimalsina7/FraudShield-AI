import gc
import json
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)


# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "transactions_clean.parquet"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# Training configuration
RANDOM_STATE = 42
TRAIN_SAMPLE = 500_000
BATCH_SIZE = 25_000

TRAIN_END = pd.Timestamp("2018-01-01")
VAL_END = pd.Timestamp("2019-01-01")

TARGET_RECALL = 0.70


# Numerical transaction and customer features
NUMERIC_FEATURES = [
    "amount",
    "hour",
    "day_of_week",
    "month",
    "is_refund",
    "is_foreign",
    "has_chip",
    "card_expired",
    "current_age",
    "yearly_income",
    "total_debt",
    "credit_score",
    "num_credit_cards"
]


# Categorical transaction and card features
CATEGORICAL_FEATURES = [
    "merchant_state",
    "card_type",
    "card_brand",
    "mcc",
    "use_chip"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
COLUMNS = FEATURES + ["date", "is_fraud"]


# Prepare consistent feature types
def prepare_features(df):

    X = df[FEATURES].copy()

    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        ).astype(np.float32)

        X[col] = X[col].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("string").fillna("UNKNOWN")

    return X


# Count transactions in each chronological split
def count_splits():

    counts = {
        "train": 0,
        "validation": 0,
        "test": 0
    }

    parquet = pq.ParquetFile(DATA_PATH)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["date"]
    ):

        dates = pd.to_datetime(batch.to_pandas()["date"])

        counts["train"] += int(
            (dates < TRAIN_END).sum()
        )

        counts["validation"] += int(
            ((dates >= TRAIN_END) & (dates < VAL_END)).sum()
        )

        counts["test"] += int(
            (dates >= VAL_END).sum()
        )

    return counts


# Randomly sample training rows without loading all data
def load_training_sample(train_count):

    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(TRAIN_SAMPLE, train_count)

    positions = np.sort(
        rng.choice(
            train_count,
            size=sample_size,
            replace=False
        )
    )

    samples = []
    offset = 0

    parquet = pq.ParquetFile(DATA_PATH)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS
    ):

        df = batch.to_pandas()
        df["date"] = pd.to_datetime(df["date"])

        train = df[df["date"] < TRAIN_END]

        count = len(train)

        if count == 0:
            continue

        start = np.searchsorted(positions, offset)
        end = np.searchsorted(positions, offset + count)

        local_positions = positions[start:end] - offset

        if len(local_positions) > 0:
            samples.append(
                train.iloc[local_positions].copy()
            )

        offset += count

    sample = pd.concat(samples, ignore_index=True)

    del samples
    gc.collect()

    X = prepare_features(sample)
    y = sample["is_fraud"].astype(np.int8).to_numpy()

    print(f"Training sample: {len(X):,}")
    print(f"Fraud cases: {y.sum():,}")
    print(f"Fraud rate: {y.mean():.4%}")

    return X, y


# Build Logistic Regression preprocessing and classifier
def build_logistic():

    preprocessor = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                dtype=np.float32
            ),
            CATEGORICAL_FEATURES
        )
    ], sparse_threshold=1.0)

    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])


# Learn categorical values from training data only
def learn_categories(X):

    return {
        col: sorted(X[col].unique().tolist())
        for col in CATEGORICAL_FEATURES
    }


# Apply consistent categories and handle unseen values
def prepare_lightgbm(X, categories):

    X = X.copy()

    for col in CATEGORICAL_FEATURES:

        values = X[col].where(
            X[col].isin(categories[col]),
            None
        )

        X[col] = pd.Categorical(
            values,
            categories=categories[col]
        )

    return X


# Build a regularized LightGBM classifier
def build_lightgbm(y):

    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=5.0,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbosity=-1
    )


# Generate predictions in memory-efficient batches
def predict_split(model, model_name, split, categories=None):

    labels = []
    probabilities = []

    parquet = pq.ParquetFile(DATA_PATH)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS
    ):

        df = batch.to_pandas()
        dates = pd.to_datetime(df["date"])

        if split == "validation":
            mask = (dates >= TRAIN_END) & (dates < VAL_END)

        elif split == "test":
            mask = dates >= VAL_END

        else:
            raise ValueError("Invalid dataset split")

        df = df[mask]

        if df.empty:
            continue

        X = prepare_features(df)

        if model_name == "lightgbm":
            X = prepare_lightgbm(X, categories)

        scores = model.predict_proba(X)[:, 1]

        labels.append(
            df["is_fraud"].to_numpy(dtype=np.int8)
        )

        probabilities.append(scores)

    return (
        np.concatenate(labels),
        np.concatenate(probabilities)
    )


# Select the highest-precision threshold meeting target recall
def select_threshold(y, scores):

    precision, recall, thresholds = precision_recall_curve(
        y, scores
    )

    precision = precision[:-1]
    recall = recall[:-1]

    valid = np.where(recall >= TARGET_RECALL)[0]

    if len(valid) == 0:
        raise RuntimeError("No suitable threshold found")

    best = valid[np.argmax(precision[valid])]

    return float(thresholds[best])


# Calculate classification and ranking metrics
def evaluate(y, scores, threshold):

    predictions = (scores >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "transactions": int(len(y)),
        "fraud_cases": int(y.sum()),
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, scores)
        ),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        }
    }


# Display evaluation results
def print_metrics(model_name, split, metrics):

    print(f"\n{model_name.upper()} - {split.upper()}")
    print("-" * 45)

    print(f"Transactions: {metrics['transactions']:,}")
    print(f"Fraud cases: {metrics['fraud_cases']:,}")
    print(f"Threshold: {metrics['threshold']:.6f}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall: {metrics['recall']:.2%}")
    print(f"F1 Score: {metrics['f1_score']:.2%}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(
        f"Average Precision: "
        f"{metrics['average_precision']:.4f}"
    )

    print("Confusion matrix:")
    print(metrics["confusion_matrix"])


# Evaluate and save each trained model
def evaluate_and_save(model, model_name, categories=None):

    print(f"\nEvaluating {model_name} on validation data...")

    y_val, val_scores = predict_split(
        model,
        model_name,
        "validation",
        categories
    )

    threshold = select_threshold(y_val, val_scores)

    val_metrics = evaluate(
        y_val,
        val_scores,
        threshold
    )

    print_metrics(model_name, "validation", val_metrics)

    del y_val, val_scores
    gc.collect()

    print(f"\nEvaluating {model_name} on test data...")

    y_test, test_scores = predict_split(
        model,
        model_name,
        "test",
        categories
    )

    test_metrics = evaluate(
        y_test,
        test_scores,
        threshold
    )

    print_metrics(model_name, "test", test_metrics)

    # Save everything needed for backend inference
    bundle = {
        "model": model,
        "model_name": model_name,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": categories,
        "threshold": threshold
    }

    model_path = MODEL_DIR / f"{model_name}_payment.joblib"

    joblib.dump(bundle, model_path)

    results = {
        "model": model_name,
        "training_sample": TRAIN_SAMPLE,
        "validation": val_metrics,
        "test": test_metrics
    }

    results_path = RESULTS_DIR / f"{model_name}_metrics.json"

    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nModel saved: {model_path}")
    print(f"Results saved: {results_path}")

    return results


# Run the complete supervised training pipeline
def main():

    start_time = time.time()

    print("=" * 50)
    print("FraudShield AI - Supervised Training")
    print("=" * 50)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    print("\nCounting dataset splits...")

    counts = count_splits()

    for split, count in counts.items():
        print(f"{split}: {count:,}")

    print("\nLoading random training sample...")

    X_train, y_train = load_training_sample(
        counts["train"]
    )

    if len(np.unique(y_train)) < 2:
        raise RuntimeError(
            "Training sample must contain both classes"
        )

    # Train Logistic Regression
    print("\nTraining Logistic Regression...")

    logistic_model = build_logistic()

    logistic_model.fit(X_train, y_train)

    logistic_results = evaluate_and_save(
        logistic_model,
        "logistic"
    )

    del logistic_model
    gc.collect()

    # Train LightGBM
    print("\nTraining LightGBM...")

    categories = learn_categories(X_train)

    X_lgb = prepare_lightgbm(
        X_train,
        categories
    )

    del X_train
    gc.collect()

    lightgbm_model = build_lightgbm(y_train)

    lightgbm_model.fit(
        X_lgb,
        y_train,
        categorical_feature=CATEGORICAL_FEATURES
    )

    del X_lgb, y_train
    gc.collect()

    lightgbm_results = evaluate_and_save(
        lightgbm_model,
        "lightgbm",
        categories
    )

    # Compare the two supervised models
    comparison = {
        "logistic": logistic_results,
        "lightgbm": lightgbm_results
    }

    comparison_path = (
        RESULTS_DIR / "supervised_comparison.json"
    )

    with open(comparison_path, "w") as file:
        json.dump(comparison, file, indent=4)

    runtime = (time.time() - start_time) / 60

    print("\n" + "=" * 50)
    print("SUPERVISED TRAINING COMPLETE")
    print("=" * 50)

    print(
        "Logistic Regression Test AP:",
        logistic_results["test"]["average_precision"]
    )

    print(
        "LightGBM Test AP:",
        lightgbm_results["test"]["average_precision"]
    )

    print(f"Total runtime: {runtime:.2f} minutes")


if __name__ == "__main__":
    main()