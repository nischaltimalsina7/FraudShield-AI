from backend.anomaly import predict_anomaly
from backend.clustering import predict_clustering


# Evaluate both unsupervised models
def predict_ensemble(
    transaction: dict,
    strategy: str = "isolation_forest"
):

    isolation = predict_anomaly(transaction)
    clustering = predict_clustering(transaction)

    iso_flag = bool(isolation["is_anomaly"])
    km_flag = bool(clustering["is_anomaly"])

    # Apply the selected detection strategy
    strategies = {
        "isolation_forest": iso_flag,
        "minibatch_kmeans": km_flag,
        "combined_or": iso_flag or km_flag,
        "combined_and": iso_flag and km_flag
    }

    if strategy not in strategies:
        raise ValueError("Invalid detection strategy")

    final_flag = strategies[strategy]

    # Measure agreement between both models
    if iso_flag and km_flag:
        agreement = "BOTH_FLAGGED"

    elif iso_flag:
        agreement = "ISOLATION_ONLY"

    elif km_flag:
        agreement = "KMEANS_ONLY"

    else:
        agreement = "NEITHER_FLAGGED"

    # Anomalies require verification, not automatic denial
    recommendation = (
        "VERIFY" if final_flag else "NO ANOMALY"
    )

    return {
        "strategy": strategy,
        "is_anomaly": final_flag,
        "recommendation": recommendation,
        "model_agreement": agreement,
        "isolation_forest": isolation,
        "minibatch_kmeans": clustering,
        "strategy_results": strategies
    }