import joblib
import pandas as pd
from pathlib import Path


# Locate the payment card model
model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "isolation_forest_payment.joblib"
)


# Load trained model and configuration
if model_path.exists():
    bundle = joblib.load(model_path)

    model = bundle["model"]
    features = bundle["features"]
    threshold = bundle["threshold"]

else:
    model = None
    features = []
    threshold = None


# Analyze incoming payment transactions
def predict_anomaly(transaction: dict):

    if model is None:
        raise RuntimeError(
            "Isolation Forest model is unavailable"
        )

    # Prepare transaction for the model pipeline
    input_data = pd.DataFrame(
        [transaction],
        columns=features
    )

    # Calculate anomaly score
    score = float(
        -model.score_samples(input_data)[0]
    )

    # Return anomaly detection results
    return {
        "anomaly_score": score,
        "is_anomaly": bool(score >= threshold)
    }