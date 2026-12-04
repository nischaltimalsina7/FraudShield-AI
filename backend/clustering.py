import joblib
import pandas as pd
import numpy as np
from pathlib import Path


# Locate the trained clustering model
model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "minibatch_kmeans.joblib"
)


# Load model and preprocessing configuration
if model_path.exists():
    bundle = joblib.load(model_path)

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    features = bundle["features"]
    threshold = bundle["threshold"]
    n_clusters = bundle["n_clusters"]

else:
    model = None
    preprocessor = None
    features = []
    threshold = None
    n_clusters = None


# Analyze transactions using cluster distances
def predict_clustering(transaction: dict):

    if model is None:
        raise RuntimeError(
            "MiniBatch K-Means model is unavailable"
        )

    # Prepare and transform transaction features
    input_data = pd.DataFrame(
        [transaction],
        columns=features
    )

    transformed = preprocessor.transform(
        input_data
    ).astype(np.float32)

    # Find the nearest cluster and its distance
    distances = model.transform(transformed)[0]

    cluster_id = int(np.argmin(distances))
    score = float(distances[cluster_id])

    # Return clustering detection results
    return {
        "anomaly_score": score,
        "threshold": float(threshold),
        "is_anomaly": bool(score >= threshold),
        "cluster_id": cluster_id,
        "n_clusters": int(n_clusters)
    }