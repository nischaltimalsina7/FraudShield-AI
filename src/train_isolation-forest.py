"""
FraudShield AI - Unsupervised Model: Isolation Forest (outlier detection)

Isolation Forest builds random trees that split the data at random points.
Unusual transactions get ISOLATED (separated from everything else) in very
few splits, so a short path = more unusual = more suspicious.

Like K-Means, it trains WITHOUT the fraud labels. Labels are only used
afterward to score it with evaluate().

Run from the project folder:
    python src/train_isolation_forest.py
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from Prepare_data.prepare_data import load_split
from train_clustering import TIME_TRENDING

MODEL_NAME = "isolation_forest"
MODEL_DIR = Path("models")

FIT_ROWS = 2000000

# max_samples = how many transactions each tree sees.
# Small = each tree only sees a rough outline, which is often enough to spot outliers.
PARAM_GRID = [
    {"max_samples": 256},
    {"max_samples": 1024},
    {"max_samples": 4096},
]
BASE_PARAMS = {"n_estimators": 200, "n_jobs": -1, "random_state": 42}


def load_data():
    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("val")

    # Same feature choice as K-Means: numeric only, no time-trending features
    numeric_cols = [c for c in X_train.select_dtypes(exclude="category").columns
                    if c not in TIME_TRENDING]

    if len(X_train) > FIT_ROWS:
        X_train = X_train.sample(n=FIT_ROWS, random_state=42)

    print(f"fitting on {len(X_train):,} training rows, {len(numeric_cols)} numeric features")
    return X_train[numeric_cols], X_val[numeric_cols], y_val


def anomaly_score(model, X):
    """score_samples is LOWER for more unusual rows, so flip the sign: higher = more suspicious."""
    return -model.score_samples(X)


def train_and_tune(X_train, X_val, y_val):
    best = None
    for params in PARAM_GRID:
        model = IsolationForest(**{**BASE_PARAMS, **params})
        model.fit(X_train)                                     # NO labels used here
        score = average_precision_score(y_val, anomaly_score(model, X_val))
        print(f"  {params}  validation PR-AUC = {score:.4f}")
        if best is None or score > best[1]:
            best = (model, score, params)

    model, _, params = best
    print(f"Best: {params}")
    return model, np.sort(anomaly_score(model, X_train))


def fraud_in_most_unusual(y, scores):
    """How much of ALL fraud is in the top 1% / 5% / 10% most unusual transactions?"""
    order = np.argsort(-scores)
    y_sorted = np.asarray(y)[order]
    for pct in [0.01, 0.05, 0.10]:
        top = y_sorted[: int(len(y_sorted) * pct)]
        print(f"  most unusual {pct:>4.0%} of transactions contain {top.sum() / y_sorted.sum():6.1%} of all fraud")


def main():
    print("Loading splits...")
    X_train, X_val, y_val = load_data()

    print("Training (no labels) and tuning...")
    model, train_scores_sorted = train_and_tune(X_train, X_val, y_val)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "train_scores_sorted": train_scores_sorted},
                MODEL_DIR / f"{MODEL_NAME}.joblib")
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")
    print(f"Score it with: python evaluate_models.py {MODEL_NAME}")


if __name__ == "__main__":
    main()
