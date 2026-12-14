import sys
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))



RESULTS = ROOT / "results"

TARGET_RECALL = 0.85
TARGET_DENY_PRECISION = 0.90

MODELS = [
    "logistic",
    "lightgbm",
    "isolation_forest",
    "minibatch_kmeans",
    "transformer",
    "random_forest"
]

# Evaluate model performance
def evaluate(labels, predictions):

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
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


# Evaluate transaction decisions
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


# Display model comparison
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


# Display decision results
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
# Load individual model thresholds
def load_thresholds():

    path = (
        ROOT / "src" / "results"
        / "decision_thresholds.json"
    )

    with open(path) as file:
        advanced = json.load(file)["thresholds"]

    isolation = joblib.load(
        ROOT / "models"
        / "isolation_forest_payment.joblib"
    )

    kmeans = joblib.load(
        ROOT / "models"
        / "minibatch_kmeans.joblib"
    )

    return {
        "logistic": float(
            advanced["logistic"]["verify_at"]
        ),
        "lightgbm": float(
            advanced["lightgbm"]["verify_at"]
        ),
        "transformer": float(
            advanced["transformer"]["verify_at"]
        ),
        "random_forest": float(
            advanced["random_forest"]["verify_at"]
        ),
        "isolation_forest": float(
            isolation["threshold"]
        ),
        "minibatch_kmeans": float(
            kmeans["threshold"]
        )
    }


# Candidate model weights
WEIGHTS = {
    "equal": [1, 1, 1, 1, 1, 1],
    "supervised_priority": [3, 3, 1, 1, 3, 3],
    "transformer_priority": [3, 3, 1, 1, 5, 2],
    "lightgbm_priority": [3, 5, 1, 1, 3, 2],
    "low_anomaly_weight": [4, 4, 1, 1, 4, 4]
}


# Convert model scores into comparable values
def prepare_scores(df, thresholds):

    raw = df[MODELS].to_numpy(dtype=float)

    limits = np.array([
        thresholds[name] for name in MODELS
    ])

    flags = (raw >= limits).astype(float)

    # Threshold-relative scores bounded between 0 and 1
    relative = np.maximum(raw, 0) / np.maximum(
        limits, 1e-12
    )

    normalized = relative / (1 + relative)

    return flags, normalized


# Generate candidate unified scores
def create_scores(df, thresholds):

    flags, normalized = prepare_scores(
        df, thresholds
    )

    strategies = {}

    for name, weights in WEIGHTS.items():

        weights = np.array(weights, dtype=float)
        weights /= weights.sum()

        strategies[f"{name}_voting"] = (
            flags @ weights
        )

        strategies[f"{name}_risk"] = (
            normalized @ weights
        )

        strategies[f"{name}_combined"] = (
            0.5 * (flags @ weights)
            + 0.5 * (normalized @ weights)
        )

    return strategies


# Select verification threshold
def select_verify(labels, scores):

    precision, recall, thresholds = (
        precision_recall_curve(labels, scores)
    )

    valid = np.where(
        recall[:-1] >= TARGET_RECALL
    )[0]

    if len(valid) == 0:
        return None

    best = valid[
        np.argmax(precision[:-1][valid])
    ]

    return float(thresholds[best])


# Select high-confidence denial threshold
def select_deny(labels, scores, verify_at):

    flagged = scores >= verify_at

    if not flagged.any():
        return None

    if labels[flagged].sum() == 0:
        return None

    precision, recall, thresholds = (
        precision_recall_curve(
            labels[flagged],
            scores[flagged]
        )
    )

    valid = np.where(
        precision[:-1] >= TARGET_DENY_PRECISION
    )[0]

    if len(valid) == 0:
        return None

    best = valid[
        np.argmax(recall[:-1][valid])
    ]

    return float(thresholds[best])


# Generate final transaction decisions
def make_decisions(scores, verify_at, deny_at):

    decisions = np.full(
        len(scores), "APPROVE", dtype="<U7"
    )

    decisions[scores >= verify_at] = "VERIFY"

    if deny_at is not None:
        decisions[scores >= deny_at] = "DENY"

    return decisions


# Evaluate individual models
def evaluate_individual(df, thresholds):

    labels = df["is_fraud"].to_numpy()

    return {
        name: evaluate(
            labels,
            df[name].to_numpy() >= thresholds[name]
        )
        for name in MODELS
    }


# Main evaluation
def main():

    print("=" * 65)
    print("FraudShield AI - Unified Decision Evaluation")
    print("=" * 65)

    thresholds = load_thresholds()

    validation = pd.read_parquet(
        RESULTS / "unified_val_predictions.parquet"
    )

    test = pd.read_parquet(
        RESULTS / "unified_test_predictions.parquet"
    )

    val_labels = validation["is_fraud"].to_numpy()
    test_labels = test["is_fraud"].to_numpy()

    # Evaluate individual models
    val_individual = evaluate_individual(
        validation, thresholds
    )

    test_individual = evaluate_individual(
        test, thresholds
    )

    print_comparison(
        val_individual, "Individual Validation"
    )

    print_comparison(
        test_individual, "Individual Test"
    )

    # Compare unified strategies on validation
    val_scores = create_scores(
        validation, thresholds
    )

    candidates = {}

    for name, scores in val_scores.items():

        verify_at = select_verify(
            val_labels, scores
        )

        if verify_at is None:
            continue

        deny_at = select_deny(
            val_labels, scores, verify_at
        )

        metrics = evaluate(
            val_labels,
            scores >= verify_at
        )

        candidates[name] = {
            **metrics,
            "verify_at": verify_at,
            "deny_at": deny_at
        }

    print_comparison(
        candidates, "Unified Validation"
    )

    # Select best validation precision
    eligible = {
        name: result
        for name, result in candidates.items()
        if result["recall"] >= TARGET_RECALL
    }

    if not eligible:
        raise RuntimeError(
            "No strategy meets recall target"
        )

    selected = max(
        eligible,
        key=lambda name: eligible[name]["precision"]
    )

    verify_at = candidates[selected]["verify_at"]
    deny_at = candidates[selected]["deny_at"]

    print(f"\nSelected strategy: {selected}")
    print(f"Verification threshold: {verify_at}")
    print(f"Denial threshold: {deny_at}")

    # Evaluate selected strategy on test data
    test_scores = create_scores(
        test, thresholds
    )[selected]

    test_metrics = evaluate(
        test_labels,
        test_scores >= verify_at
    )

    val_decisions = make_decisions(
        val_scores[selected],
        verify_at,
        deny_at
    )

    test_decisions = make_decisions(
        test_scores,
        verify_at,
        deny_at
    )

    val_decision_results = evaluate_decisions(
        val_labels, val_decisions
    )

    test_decision_results = evaluate_decisions(
        test_labels, test_decisions
    )

    print_decisions(
        val_decision_results, "Validation"
    )

    print_decisions(
        test_decision_results, "Test"
    )

    # Save final evaluation
    weight_name, score_type = selected.rsplit("_", 1)

    results = {
        "selected_strategy": selected,
        "models": MODELS,
        "weights": dict(
            zip(MODELS, WEIGHTS[weight_name])
        ),
        "score_type": score_type,
        "model_thresholds": thresholds,
        "verify_at": verify_at,
        "deny_at": deny_at,
        "target_recall": TARGET_RECALL,
        "target_deny_precision": TARGET_DENY_PRECISION,
        "individual_validation": val_individual,
        "individual_test": test_individual,
        "validation_candidates": candidates,
        "validation": candidates[selected],
        "test": test_metrics,
        "validation_decisions": val_decision_results,
        "test_decisions": test_decision_results
    }

    path = RESULTS / "unified_evaluation.json"

    with open(path, "w") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL UNIFIED SYSTEM PERFORMANCE")
    print("=" * 65)

    print(f"Strategy: {selected}")
    print(f"Accuracy: {test_metrics['accuracy']:.4%}")
    print(f"Precision: {test_metrics['precision']:.4%}")
    print(f"Recall: {test_metrics['recall']:.4%}")
    print(f"F1 Score: {test_metrics['f1_score']:.4%}")

    print(
        "Denial precision: "
        f"{test_decision_results['DENY']['fraud_rate']:.4%}"
    )

    print(f"\nResults saved: {path}")


if __name__ == "__main__":
    main()