import joblib
import pandas as pd
from pathlib import Path

# Locate the trained model
model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "isolation_forest_aligned.joblib"
)

# Load model if available
if model_path.exists():
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]
    threshold = bundle["threshold"]
else:
    model = None
    features = []
    threshold = None

# Calculate transaction anomaly score
def predict_anomaly(transaction: dict):

    if model is None:
        raise RuntimeError("Isolation Forest model is unavailable")

    input_data = pd.DataFrame([transaction], columns=features)

    score = float(-model.score_samples(input_data)[0])

    return {
        "anomaly_score": score,
        "is_anomaly": score >= threshold
    }