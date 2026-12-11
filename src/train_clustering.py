"""
needed to push to main
FraudShield AI - Unsupervised Model: K-Means Clustering (outlier detection)

K-Means groups transactions into K clusters WITHOUT using the fraud labels.
Most transactions are normal, so the cluster centers describe normal behavior.
A transaction far from every center is an OUTLIER -> suspicious.

    fraud score = how far the transaction is from its nearest cluster center

The labels are only used AFTERWARD, to score the model with evaluate() and to
see which clusters have the most fraud.

Run from the project folder:
    python src/train_clustering.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from Prepare_data.prepare_data import load_split

MODEL_NAME = "kmeans"
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

# K-Means only needs a sample to find the clusters (it's unsupervised and fast)
FIT_ROWS = 500000

# Number of clusters to try. Best one on validation PR-AUC wins.
K_VALUES = [10, 20, 50]

# Features that keep GROWING over time. 2018/2019 transactions always have bigger
# values than 2010-2017 ones, so they would look "far from normal" just for being
# newer. Distance-based methods must leave them out.
TIME_TRENDING = ["card_txn_count_so_far", "account_age_years", "year_pin_last_changed",
                 "years_since_pin_change", "card_expired", "current_age"]


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
def load_data():
    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("val")

    # K-Means measures DISTANCE, so it uses the numeric columns only.
    # (One-hot encoding mcc / merchant_state would add hundreds of columns that
    #  swamp the distance. is_online, is_foreign, etc. already carry that info.)
    numeric_cols = [c for c in X_train.select_dtypes(exclude="category").columns
                    if c not in TIME_TRENDING]

    if len(X_train) > FIT_ROWS:
        X_train = X_train.sample(n=FIT_ROWS, random_state=42)
        y_train = y_train.loc[X_train.index]

    print(f"fitting on {len(X_train):,} training rows, {len(numeric_cols)} numeric features")
    return X_train[numeric_cols], y_train, X_val[numeric_cols], y_val


# ---------------------------------------------------------------------------
# Step 2 + 3: Scale, cluster, score by distance
# ---------------------------------------------------------------------------
def build_model(k):
    """Scale features (fit on train only) then find k clusters."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("kmeans", MiniBatchKMeans(n_clusters=k, batch_size=10_000, n_init=3, random_state=42)),
    ])


def distance_to_nearest_center(model, X):
    """transform() gives the distance to EVERY center; keep the closest one."""
    return model.transform(X).min(axis=1)


def to_percentile(distances, train_distances_sorted):
    """Turn raw distances into 0-1 scores: 0.99 = more unusual than 99% of training rows.

    This makes the score readable and lets the approval/verify/deny thresholds work.
    """
    return np.searchsorted(train_distances_sorted, distances) / len(train_distances_sorted)


def train_and_tune(X_train, X_val, y_val):
    best = None
    for k in K_VALUES:
        model = build_model(k)
        model.fit(X_train)                                   # NO labels used here
        val_dist = distance_to_nearest_center(model, X_val)
        score = average_precision_score(y_val, val_dist)     # labels only used to SCORE
        print(f"  K={k:<4} validation PR-AUC = {score:.4f}")
        if best is None or score > best[1]:
            best = (model, score, k)

    model, _, k = best
    print(f"Best K = {k}")
    train_dist_sorted = np.sort(distance_to_nearest_center(model, X_train))
    return model, train_dist_sorted


# ---------------------------------------------------------------------------
# Step 4: What do the clusters look like? (for the report)
# ---------------------------------------------------------------------------
def summarize_clusters(model, X_train, y_train):
    """Fraud rate per cluster + what a typical transaction in each cluster looks like."""
    clusters = model.predict(X_train)
    describe_cols = [c for c in ["amount", "is_online", "hour", "is_foreign",
                                 "new_merchant_for_card", "txns_last_24h"] if c in X_train.columns]

    summary = X_train[describe_cols].groupby(clusters).mean()
    summary.insert(0, "transactions", pd.Series(clusters).value_counts().sort_index())
    summary.insert(1, "fraud_rate", y_train.groupby(clusters).mean())
    summary = summary.sort_values("fraud_rate", ascending=False)
    summary.index.name = "cluster"

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.round(4).to_csv(RESULTS_DIR / f"{MODEL_NAME}_cluster_summary.csv")

    overall = y_train.mean()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(summary.index.astype(str), summary["fraud_rate"] * 100)
    ax.axhline(overall * 100, linestyle="--", color="gray", label=f"overall {overall:.3%}")
    ax.set(title="Fraud rate per cluster (clusters found WITHOUT labels)",
           xlabel="Cluster (sorted by fraud rate)", ylabel="Fraud rate (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{MODEL_NAME}_fraud_rate_per_cluster.png", dpi=120)
    plt.close(fig)

    print(f"\nRiskiest clusters (overall fraud rate {overall:.3%}):")
    print(summary.head(5).round(3).to_string())


# ---------------------------------------------------------------------------
# Step 5: Score and save
# ---------------------------------------------------------------------------
def main():
    print("Loading splits...")
    X_train, y_train, X_val, y_val = load_data()

    print("Clustering (no labels) and tuning K...")
    model, train_dist_sorted = train_and_tune(X_train, X_val, y_val)
    summarize_clusters(model, X_train, y_train)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "train_dist_sorted": train_dist_sorted},
                MODEL_DIR / f"{MODEL_NAME}.joblib")
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")
    print(f"Score it with: python evaluate_models.py {MODEL_NAME}")


if __name__ == "__main__":
    main()
