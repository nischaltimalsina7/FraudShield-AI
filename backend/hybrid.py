import json

from pathlib import Path
from backend.supervised import predict_supervised
from backend.anomaly import predict_anomaly
from backend.clustering import predict_clustering


# Locate the evaluated decision configuration
ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "results" / "hybrid_evaluation.json"


# Load the validated decision strategy
def load_config():

    if not CONFIG_PATH.exists():
        return None

    with open(CONFIG_PATH, "r") as file:
        return json.load(file)


config = load_config()


# Generate the final transaction decision
def predict_hybrid(transaction):

    if config is None:
        raise RuntimeError(
            "Hybrid evaluation configuration is unavailable"
        )

    strategy = config["selected_strategy"]

    if strategy != "all_models_majority":
        raise RuntimeError(
            "Unsupported hybrid decision strategy"
        )

    deny_threshold = config["deny_threshold"]

    # Generate supervised predictions
    supervised = predict_supervised(transaction)

    logistic = supervised["logistic"]
    lightgbm = supervised["lightgbm"]

    # Generate unsupervised predictions
    isolation = predict_anomaly(transaction)
    kmeans = predict_clustering(transaction)

    # Collect individual model votes
    votes = {
        "logistic": bool(logistic["is_fraud"]),
        "lightgbm": bool(lightgbm["is_fraud"]),
        "isolation_forest": bool(isolation["is_anomaly"]),
        "minibatch_kmeans": bool(kmeans["is_anomaly"])
    }

    suspicious_votes = sum(votes.values())

    # Require at least three suspicious model votes
    is_suspicious = suspicious_votes >= 3

    risk_score = lightgbm["risk_score"]

    # Apply the evaluated decision policy
    if not is_suspicious:

        decision = "APPROVE"

        reason = "Fewer than three models flagged the transaction."

    elif (
        deny_threshold is not None
        and risk_score >= deny_threshold
    ):

        decision = "DENY"

        reason = "Majority agreement and high LightGBM risk score."

    else:

        decision = "VERIFY"

        reason = "Multiple models detected suspicious behavior."

    # Return the final decision and individual predictions
    return {
        "strategy": strategy,
        "decision": decision,
        "reason": reason,
        "risk_score": risk_score,
        "deny_threshold": deny_threshold,
        "is_suspicious": is_suspicious,
        "suspicious_votes": suspicious_votes,
        "total_models": 4,
        "model_votes": votes,
        "models": {
            "logistic": logistic,
            "lightgbm": lightgbm,
            "isolation_forest": isolation,
            "minibatch_kmeans": kmeans
        }
    }