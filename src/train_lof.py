"""
FraudShield AI - Unsupervised Model: Local Outlier Factor (KNN outlier detection)

LOF looks at each transaction's K nearest neighbors. If the transaction sits in
a much EMPTIER neighborhood than its neighbors do, it is a local outlier.
Unlike Isolation Forest (global, random splits), LOF judges "unusual" relative
to the local crowd, e.g. a $500 charge among transactions that are usually $20.

Like K-Means and Isolation Forest, it trains WITHOUT the fraud labels.

Run from src/:
    python train_lof.py
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from Prepare_data.prepare_data import load_split
from train_clustering import TIME_TRENDING

MODEL_NAME = "lof"
MODEL_DIR = Path("models")

# ponytail: LOF compares every row to its neighbors, so cost grows with fit rows.
# 50k is minutes, not hours. Raise it if the val PR-AUC keeps climbing with size.
FIT_ROWS = 50_000
TUNE_ROWS = 200_000          # val sample used to pick K (full val is ~935k rows)
# The old grid (5, 10, 20) is far too local here. Fraud isn't a few lone points:
# it comes in bursts that look alike (same card, same kind of merchant, minutes
# apart), so a fraud row's 10 nearest neighbors are often OTHER fraud rows and it
# looks perfectly "normal" to LOF. K has to be bigger than those little fraud
# groups before LOF can see them as odd. Bigger K = slower scoring.
K_VALUES = [20, 50, 100, 200]


def load_data():
    X_train, _, _ = load_split("train")
    X_val, y_val, _ = load_split("val")

    # Same feature choice as K-Means / Isolation Forest: numeric only, no time-trending
    numeric_cols = [c for c in X_train.select_dtypes(exclude="category").columns
                    if c not in TIME_TRENDING]

    X_train = X_train.sample(n=min(FIT_ROWS, len(X_train)), random_state=42)
    X_val = X_val.sample(n=min(TUNE_ROWS, len(X_val)), random_state=42)
    y_val = y_val.loc[X_val.index]

    print(f"fitting on {len(X_train):,} training rows, {len(numeric_cols)} numeric features")
    return X_train[numeric_cols], X_val[numeric_cols], y_val


def build_model(k):
    # novelty=True -> can score NEW rows (val/test) after fitting on train
    return Pipeline([
        ("scale", StandardScaler()),     # distances need features on the same scale
        ("lof", LocalOutlierFactor(n_neighbors=k, novelty=True, n_jobs=-1)),
    ])


def anomaly_score(model, X):
    """score_samples is LOWER for more unusual rows, so flip the sign: higher = more suspicious."""
    return -model.score_samples(X)


def train_and_tune(X_train, X_val, y_val):
    best = None
    for k in K_VALUES:
        model = build_model(k).fit(X_train)                    # NO labels used here
        score = average_precision_score(y_val, anomaly_score(model, X_val))
        print(f"  K={k:<4} validation PR-AUC = {score:.4f}")
        if best is None or score > best[1]:
            best = (model, score, k)

    model, _, k = best
    print(f"Best K = {k}")
    return model, np.sort(anomaly_score(model, X_train))


def main():
    print("Loading splits...")
    X_train, X_val, y_val = load_data()

    print("Fitting (no labels) and tuning K...")
    model, train_scores_sorted = train_and_tune(X_train, X_val, y_val)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "train_scores_sorted": train_scores_sorted},
                MODEL_DIR / f"{MODEL_NAME}.joblib")
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")
    print(f"Score it with: python evaluate_models.py {MODEL_NAME}")


if __name__ == "__main__":
    main()
