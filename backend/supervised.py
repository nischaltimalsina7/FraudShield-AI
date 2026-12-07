import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# Locate trained model artifacts
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"

LOGISTIC_PATH = MODEL_DIR / "logistic_payment.joblib"
LIGHTGBM_PATH = MODEL_DIR / "lightgbm_payment.joblib"


# Load trained models
def load_model(path):

    if not path.exists():
        return None

    return joblib.load(path)


logistic_bundle = load_model(LOGISTIC_PATH)
lightgbm_bundle = load_model(LIGHTGBM_PATH)


# Prepare transaction features consistently with training
def prepare_features(transaction, bundle):

    X = pd.DataFrame(
        [transaction],
        columns=bundle["features"]
    )

    # Prepare numerical features
    for col in bundle["numeric_features"]:

        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        ).astype(np.float32)

        X[col] = X[col].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

    # Prepare categorical features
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


# Generate a supervised model prediction
def predict_model(transaction, bundle):

    if bundle is None:
        raise RuntimeError("Supervised model is unavailable")

    # Ensure all required transaction features are provided
    missing = [
        feature
        for feature in bundle["features"]
        if feature not in transaction
        or transaction[feature] is None
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {', '.join(missing)}"
        )

    X = prepare_features(transaction, bundle)

    model = bundle["model"]

    risk_score = float(
        model.predict_proba(X)[0, 1]
    )

    threshold = float(bundle["threshold"])

    return {
        "risk_score": risk_score,
        "threshold": threshold,
        "is_fraud": bool(risk_score >= threshold)
    }


# Predict using Logistic Regression
def predict_logistic(transaction):

    return predict_model(
        transaction,
        logistic_bundle
    )


# Predict using LightGBM
def predict_lightgbm(transaction):

    return predict_model(
        transaction,
        lightgbm_bundle
    )


# Generate predictions from both supervised models
def predict_supervised(transaction):

    return {
        "logistic": predict_logistic(transaction),
        "lightgbm": predict_lightgbm(transaction)
    }