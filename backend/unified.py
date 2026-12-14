import json
import math
import joblib

from pathlib import Path
from functools import lru_cache
from backend import advanced

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "results" / "unified_evaluation.json"
)

# Isolation Forest scoring
def predict_isolation(df, bundle):
    X = df[bundle["features"]]
    return -bundle["model"].score_samples(X)


# MiniBatch K-Means scoring
def predict_kmeans(df, bundle):
    X = df[bundle["features"]]
    X = bundle["preprocessor"].transform(X)
    X = X.astype("float32")
    return bundle["model"].transform(X).min(axis=1)

# Load original unsupervised models
@lru_cache(maxsize=1)
def load_unsupervised_models():

    isolation = joblib.load(
        ROOT / "models" / "isolation_forest_payment.joblib"
    )

    kmeans = joblib.load(
        ROOT / "models" / "minibatch_kmeans.joblib"
    )

    return isolation, kmeans


# Load evaluated configuration
def load_config():

    if not CONFIG_PATH.exists():
        raise RuntimeError(
            "Unified evaluation configuration missing"
        )

    with open(CONFIG_PATH) as file:
        return json.load(file)


# Calculate unified risk score
def calculate_score(scores, config):

    weights = config["weights"]
    thresholds = config["model_thresholds"]

    total_weight = sum(weights.values())

    voting_score = 0.0
    normalized_score = 0.0

    for name in config["models"]:

        score = float(scores[name])

        if not math.isfinite(score):
            raise RuntimeError(
                f"Invalid score from {name}"
            )

        threshold = thresholds[name]

        weight = weights[name] / total_weight

        flagged = score >= threshold

        relative = max(score, 0) / max(
            threshold, 1e-12
        )

        normalized = relative / (1 + relative)

        voting_score += weight * int(flagged)

        normalized_score += weight * normalized

    score_type = config["score_type"]

    if score_type == "voting":
        return voting_score

    if score_type == "risk":
        return normalized_score

    if score_type == "combined":
        return (
            0.5 * voting_score
            + 0.5 * normalized_score
        )

    raise RuntimeError("Unknown scoring strategy")


# Generate final transaction decision
def make_unified_decision(score, config):

    verify_at = config["verify_at"]
    deny_at = config["deny_at"]

    if deny_at is not None and score >= deny_at:
        return "DENY"

    if score >= verify_at:
        return "VERIFY"

    return "APPROVE"


# Run all six trained models
def predict_unified(transaction_id):

    config = load_config()

    state = advanced._load()

    # Validate transaction ID
    if transaction_id not in state["test"].index:
        raise KeyError(
            f"Transaction {transaction_id} not found"
        )

    fields, info = advanced.transaction_fields(
        transaction_id
    )

    row = state["test"].loc[[transaction_id]]

    X = row[state["columns"]]

    models = state["models"]

    # Supervised and deep learning predictions
    scores = {
        "logistic": float(
            models["logistic"].predict_proba(X)[0, 1]
        ),

        "lightgbm": float(
            models["lightgbm"].predict_proba(X)[0, 1]
        ),

        "random_forest": float(
            advanced._score_random_forest(
                models["random_forest"], X
            )[0]
        ),

        "transformer": float(
            advanced._score_transformer(
                models["transformer"], X
            )[0]
        )
    }

    # Unsupervised model predictions
    isolation, kmeans = load_unsupervised_models()

    scores["isolation_forest"] = float(
        predict_isolation(row, isolation)[0]
    )

    scores["minibatch_kmeans"] = float(
        predict_kmeans(row, kmeans)[0]
    )

    # Collect individual model results
    results = {}

    for name in config["models"]:

        threshold = config["model_thresholds"][name]

        flagged = scores[name] >= threshold

        results[name] = {
            "score": scores[name],
            "threshold": threshold,
            "is_suspicious": bool(flagged),
            "prediction": (
                "SUSPICIOUS" if flagged else "NORMAL"
            )
        }

    # Calculate final unified score
    final_score = calculate_score(scores, config)

    decision = make_unified_decision(
        final_score, config
    )

    suspicious_votes = sum(
        result["is_suspicious"]
        for result in results.values()
    )

    # Return unified prediction results
    return {
        "transaction_id": transaction_id,
        "transaction": {**fields, **info},
        "strategy": config["selected_strategy"],
        "decision": decision,
        "risk_score": final_score,
        "verify_at": config["verify_at"],
        "deny_at": config["deny_at"],
        "suspicious_votes": suspicious_votes,
        "total_models": len(results),
        "models": results
    }