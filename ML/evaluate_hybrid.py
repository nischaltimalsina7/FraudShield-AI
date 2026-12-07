import gc
import json
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "transactions_clean.parquet"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# Evaluation configuration
BATCH_SIZE = 25_000

TRAIN_END = pd.Timestamp("2018-01-01")
VAL_END = pd.Timestamp("2019-01-01")

TARGET_RECALL = 0.70
DENY_PRECISION = 0.90


# Load all trained model artifacts
def load_models():

    paths = {
        "logistic": "logistic_payment.joblib",
        "lightgbm": "lightgbm_payment.joblib",
        "isolation": "isolation_forest_payment.joblib",
        "kmeans": "minibatch_kmeans.joblib"
    }

    models = {}

    for name, filename in paths.items():

        path = MODEL_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        models[name] = joblib.load(path)

        print(f"Loaded: {filename}")

    return models


# Prepare supervised model features
def prepare_supervised(df, bundle):

    X = df[bundle["features"]].copy()

    for col in bundle["numeric_features"]:

        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        ).astype(np.float32)

        X[col] = X[col].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

    for col in bundle["categorical_features"]:

        X[col] = X[col].astype("string").fillna("UNKNOWN")

    # Align LightGBM categories with training data
    if bundle["model_name"] == "lightgbm":

        categories = bundle["categories"]

        for col in bundle["categorical_features"]:

            values = X[col].where(
                X[col].isin(categories[col]),
                None
            )

            X[col] = pd.Categorical(
                values,
                categories=categories[col]
            )

    return X


# Generate supervised model scores
def predict_supervised(df, bundle):

    X = prepare_supervised(df, bundle)

    return bundle["model"].predict_proba(X)[:, 1]


# Generate Isolation Forest anomaly scores
def predict_isolation(df, bundle):

    X = df[bundle["features"]]

    return -bundle["model"].score_samples(X)


# Generate MiniBatch K-Means anomaly scores
def predict_kmeans(df, bundle):

    X = df[bundle["features"]]

    transformed = bundle["preprocessor"].transform(X)

    transformed = transformed.astype(np.float32)

    distances = bundle["model"].transform(transformed)

    return distances.min(axis=1)


# Collect predictions using memory-efficient batches
def collect_predictions(models, split):

    required_columns = {"date", "is_fraud"}

    for bundle in models.values():

        required_columns.update(bundle["features"])

    parquet = pq.ParquetFile(DATA_PATH)

    collected = {
        "labels": [],
        "logistic": [],
        "lightgbm": [],
        "isolation": [],
        "kmeans": []
    }

    processed = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=sorted(required_columns)
    ):

        df = batch.to_pandas()

        dates = pd.to_datetime(df["date"])

        if split == "validation":

            mask = (
                (dates >= TRAIN_END)
                & (dates < VAL_END)
            )

        elif split == "test":

            mask = dates >= VAL_END

        else:

            raise ValueError("Invalid dataset split")

        df = df[mask]

        if df.empty:
            continue

        # Predict using all four models
        collected["labels"].append(
            df["is_fraud"].to_numpy(dtype=np.int8)
        )

        collected["logistic"].append(
            predict_supervised(df, models["logistic"])
        )

        collected["lightgbm"].append(
            predict_supervised(df, models["lightgbm"])
        )

        collected["isolation"].append(
            predict_isolation(df, models["isolation"])
        )

        collected["kmeans"].append(
            predict_kmeans(df, models["kmeans"])
        )

        processed += len(df)

        if processed % 100_000 < len(df):

            print(f"Processed: {processed:,}")

    if processed == 0:

        raise RuntimeError(f"No transactions in {split}")

    print(f"Total {split} transactions: {processed:,}")

    return {
        name: np.concatenate(values)
        for name, values in collected.items()
    }


# Convert model scores into individual fraud flags
def create_flags(predictions, models):

    flags = {}

    for name in models:

        flags[name] = (
            predictions[name] >= models[name]["threshold"]
        )

    return flags


# Define individual and combined detection strategies
def create_strategies(flags):

    lgb = flags["lightgbm"]
    lr = flags["logistic"]
    iso = flags["isolation"]
    km = flags["kmeans"]

    return {
        "lightgbm_only": lgb,

        "logistic_only": lr,

        "isolation_only": iso,

        "kmeans_only": km,

        "supervised_or": lgb | lr,

        "supervised_and": lgb & lr,

        "lightgbm_isolation_or": lgb | iso,

        "lightgbm_kmeans_or": lgb | km,

        "supervised_with_anomaly": (
            lgb | (lr & (iso | km))
        ),

        "all_models_or": (
            lgb | lr | iso | km
        ),

        "all_models_majority": (
            lgb.astype(np.int8)
            + lr.astype(np.int8)
            + iso.astype(np.int8)
            + km.astype(np.int8)
        ) >= 3
    }


# Calculate binary classification metrics
def evaluate(labels, predictions):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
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

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }


# Evaluate every detection strategy
def evaluate_strategies(labels, strategies):

    results = {}

    for name, predictions in strategies.items():

        results[name] = evaluate(
            labels,
            predictions
        )

    return results


# Print a compact model comparison
def print_comparison(results, split):

    print("\n" + "=" * 100)
    print(f"{split.upper()} STRATEGY COMPARISON")
    print("=" * 100)

    print(
        f"{'Strategy':<30}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'FP':>12}"
        f"{'FN':>12}"
    )

    print("-" * 100)

    for name, metrics in results.items():

        print(
            f"{name:<30}"
            f"{metrics['precision']:>11.2%} "
            f"{metrics['recall']:>11.2%} "
            f"{metrics['f1_score']:>11.2%} "
            f"{metrics['false_positive']:>12,}"
            f"{metrics['false_negative']:>12,}"
        )


# Select a strategy using validation results only
def select_strategy(results):

    eligible = {
        name: metrics
        for name, metrics in results.items()
        if metrics["recall"] >= TARGET_RECALL
    }

    if not eligible:

        raise RuntimeError(
            "No strategy meets the target recall"
        )

    return max(
        eligible,
        key=lambda name: eligible[name]["precision"]
    )


# Select a high-confidence denial threshold
def select_deny_threshold(labels, scores, flagged):

    # Only consider transactions flagged by the selected strategy
    eligible_labels = labels[flagged]
    eligible_scores = scores[flagged]

    if len(eligible_labels) == 0:
        return None

    if eligible_labels.sum() == 0:
        return None

    precision, recall, thresholds = precision_recall_curve(
        eligible_labels,
        eligible_scores
    )

    precision = precision[:-1]
    recall = recall[:-1]

    valid = np.where(
        precision >= DENY_PRECISION
    )[0]

    if len(valid) == 0:

        return None

    best = valid[np.argmax(recall[valid])]

    return float(thresholds[best])


# Generate final transaction decisions
def make_decisions(flagged, scores, deny_threshold):

    decisions = np.full(
        len(flagged),
        "APPROVE",
        dtype="<U7"
    )

    decisions[flagged] = "VERIFY"

    if deny_threshold is not None:

        deny = flagged & (scores >= deny_threshold)

        decisions[deny] = "DENY"

    return decisions


# Evaluate legitimate and fraudulent transactions per decision
def evaluate_decisions(labels, decisions):

    results = {}

    for decision in ["APPROVE", "VERIFY", "DENY"]:

        mask = decisions == decision

        total = int(mask.sum())

        fraud = int(
            ((labels == 1) & mask).sum()
        )

        legitimate = int(
            ((labels == 0) & mask).sum()
        )

        results[decision] = {
            "total": total,
            "fraud": fraud,
            "legitimate": legitimate,

            "fraud_rate": (
                fraud / total if total else 0.0
            )
        }

    return results


# Print the three final decision categories
def print_decisions(results, split):

    print(f"\n{split.upper()} DECISION RESULTS")
    print("-" * 65)

    print(
        f"{'Decision':<12}"
        f"{'Total':>12}"
        f"{'Fraud':>12}"
        f"{'Legitimate':>15}"
        f"{'Fraud rate':>14}"
    )

    for name, metrics in results.items():

        print(
            f"{name:<12}"
            f"{metrics['total']:>12,}"
            f"{metrics['fraud']:>12,}"
            f"{metrics['legitimate']:>15,}"
            f"{metrics['fraud_rate']:>13.2%} "
        )


# Run the complete hybrid evaluation
def main():

    start_time = time.time()

    print("=" * 60)
    print("FraudShield AI - Hybrid Model Evaluation")
    print("=" * 60)

    models = load_models()

    # Evaluate validation data
    print("\nGenerating validation predictions...")

    validation = collect_predictions(
        models, "validation"
    )

    val_flags = create_flags(validation, models)

    val_strategies = create_strategies(val_flags)

    val_results = evaluate_strategies(
        validation["labels"],
        val_strategies
    )

    print_comparison(val_results, "validation")

    # Choose the best eligible detection strategy
    selected = select_strategy(val_results)

    print(f"\nSelected strategy: {selected}")

    print(
        f"Validation precision: "
        f"{val_results[selected]['precision']:.2%}"
    )

    print(
        f"Validation recall: "
        f"{val_results[selected]['recall']:.2%}"
    )

    # Determine the denial threshold using validation only
    deny_threshold = select_deny_threshold(
        validation["labels"],
        validation["lightgbm"],
        val_strategies[selected]
    )

    print(f"\nSelected denial threshold: {deny_threshold}")

    if deny_threshold is None:

        print(
            "No threshold meets the denial precision target."
        )

        print("Automatic denial will remain disabled.")

    val_decisions = make_decisions(
        val_strategies[selected],
        validation["lightgbm"],
        deny_threshold
    )

    val_decision_results = evaluate_decisions(
        validation["labels"],
        val_decisions
    )

    print_decisions(
        val_decision_results, "validation"
    )

    # Release validation arrays before testing
    del validation
    del val_flags
    del val_strategies
    del val_decisions

    gc.collect()

    # Evaluate test data without changing selected thresholds
    print("\nGenerating test predictions...")

    test = collect_predictions(models, "test")

    test_flags = create_flags(test, models)

    test_strategies = create_strategies(test_flags)

    test_results = evaluate_strategies(
        test["labels"],
        test_strategies
    )

    print_comparison(test_results, "test")

    test_decisions = make_decisions(
        test_strategies[selected],
        test["lightgbm"],
        deny_threshold
    )

    test_decision_results = evaluate_decisions(
        test["labels"],
        test_decisions
    )

    print_decisions(
        test_decision_results, "test"
    )

    # Save the selected strategy and evaluation results
    results = {
        "selected_strategy": selected,

        "target_recall": TARGET_RECALL,

        "target_deny_precision": DENY_PRECISION,

        "deny_threshold": deny_threshold,

        "model_thresholds": {
            name: float(bundle["threshold"])
            for name, bundle in models.items()
        },

        "validation": val_results,

        "test": test_results,

        "validation_decisions": val_decision_results,

        "test_decisions": test_decision_results
    }

    results_path = (
        RESULTS_DIR / "hybrid_evaluation.json"
    )

    with open(results_path, "w") as file:

        json.dump(results, file, indent=4)

    runtime = (time.time() - start_time) / 60

    print("\n" + "=" * 60)
    print("HYBRID EVALUATION COMPLETE")
    print("=" * 60)

    print(f"Selected strategy: {selected}")

    print(
        f"Test precision: "
        f"{test_results[selected]['precision']:.2%}"
    )

    print(
        f"Test recall: "
        f"{test_results[selected]['recall']:.2%}"
    )

    print(
        f"Test F1 score: "
        f"{test_results[selected]['f1_score']:.2%}"
    )

    print(f"Results saved: {results_path}")

    print(f"Total runtime: {runtime:.2f} minutes")


if __name__ == "__main__":
    main()