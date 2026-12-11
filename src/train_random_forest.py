"""
FraudShield AI - Model 4: Random Forest

Same structure as train_lightgbm.py:
    1. load the same splits             (prepare_data.load_split)
    2. prepare features for this model  (category columns -> numbers)
    3. train on train, tune on val
    4. (scoring is separate: python evaluate_models.py)
    5. save the model                   (models/)

How it works: hundreds of decision trees, each trained on a random sample of rows
and looking at a random subset of features at every split. Each tree votes;
fraud probability = average vote. LightGBM builds trees one after another, each
fixing the last one's mistakes (boosting). Random Forest builds them independently
and averages them (bagging). It's a good "classical" comparison for your professor's
"classical data -> try classical things" point.

Run from the project folder:
    python src/train_random_forest.py

It's slower than LightGBM. With the defaults below expect roughly 5-20 minutes per
grid row, depending on your CPU. Lower NORMAL_ROWS / max_samples while experimenting.
"""

import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from Prepare_data.prepare_data import load_split

MODEL_NAME = "random_forest"
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

# Keep ALL training fraud + this many random normal transactions.
# The old MAX_TRAIN_ROWS = 500k random rows kept only ~720 of the 10,343 fraud cases
# (7%). That's the main reason RF trailed: it barely saw any fraud. Normal rows are
# cheap to drop, fraud rows are not. Lower this if you run out of RAM.
NORMAL_ROWS = 1_500_000
SEED = 42

# ---------------------------------------------------------------------------
# Settings to try (each dict = one training run). Best one on validation wins.
# Values here override BASE_PARAMS. Change one thing at a time.
# ---------------------------------------------------------------------------
# min_samples_leaf  smallest group a leaf can hold (like LightGBM's min_child_samples).
#                   Small = can learn rare fraud patterns, large = less overfitting.
# class_weight None beat "balanced_subsample" in the README runs, keep it.
# Bigger leaves average more rows, so scores are smoother (fewer ties at the top),
# which is exactly what PR-AUC rewards.
PARAM_GRID = [
    {"min_samples_leaf": 5, "max_features": 0.5, "class_weight": None},
    {"min_samples_leaf": 20, "max_features": 0.5, "class_weight": None},
]

# Settings shared by every run
BASE_PARAMS = {
    "n_estimators": 300,                     # number of trees (more = steadier, slower)
    "max_depth": None,                       # None = grow until leaves are pure / hit min_samples_leaf
    "min_samples_leaf": 1,
    "max_features": "sqrt",                  # features considered at each split ("sqrt", 0.3, 0.5)
    "class_weight": "balanced_subsample",    # fraud weight recomputed inside each tree's sample
    "max_samples": 0.5,                      # each tree trains on 50% of the rows (None = all: +PR-AUC, ~2x slower)
    "n_jobs": -1,                            # use all CPU cores
    "random_state": 42,
}

# Rows of TRAIN used to measure train PR-AUC (only for spotting overfitting)
TRAIN_CHECK_ROWS = 300_000


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
def load_data():
    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("val")

    fraud_idx = y_train.index[y_train == 1]
    normal_idx = y_train.index[y_train == 0]
    if NORMAL_ROWS and len(normal_idx) > NORMAL_ROWS:
        normal_idx = normal_idx.to_series().sample(n=NORMAL_ROWS, random_state=SEED).index
    keep = fraud_idx.union(normal_idx)
    X_train, y_train = X_train.loc[keep], y_train.loc[keep]

    print(f"train: {len(X_train):,} rows, {y_train.sum():,} fraud (all of it)")
    return X_train, y_train, X_val, y_val


# ---------------------------------------------------------------------------
# Step 2: Model-specific preparation
# ---------------------------------------------------------------------------
SMOOTHING = 100   # a category needs ~100 rows before its own fraud rate outweighs the overall rate


def fit_rates(X, y):
    """Fraud rate of every category, learned from TRAIN only (no peeking at val/test).

    Why not ordinal codes (mcc 5411 -> 37)? Those numbers are arbitrary, so a tree
    needs dozens of 'code < N' splits to group the risky categories. With fraud
    rates, risky categories sit next to each other and one split separates them.
    (Tested: val PR-AUC 0.048 -> 0.277 at 500k rows.)

    Rare categories are pulled toward the overall rate so 1 fraud in 2 rows
    doesn't become a 50% fraud rate.
    """
    prior = float(y.mean())
    rates = {"_prior": prior}
    for col in X.columns:
        if isinstance(X[col].dtype, pd.CategoricalDtype):
            g = y.groupby(X[col], observed=True).agg(["sum", "count"])
            rates[col] = (g["sum"] + SMOOTHING * prior) / (g["count"] + SMOOTHING)
        elif X[col].dtype == object:
            raise TypeError(f"Column '{col}' is text, not 'category'. Rerun prepare_data.py.")
    return rates


def encode_out_of_fold(X, y, n_folds=5):
    """Encode the TRAINING rows with rates learned from the OTHER folds.

    If a row's own label is part of its category's fraud rate, the forest sees a
    feature that partly contains the answer, trusts it too much on train, and
    then does worse on val/test. Splitting train into 5 parts and encoding each
    part with rates from the other 4 removes that. Val/test still use rates from
    ALL of train (fit_rates + encode), same as before.
    """
    folds = np.random.RandomState(SEED).randint(0, n_folds, size=len(X))
    parts = []
    for k in range(n_folds):
        inside = folds == k
        parts.append(encode(X[inside], fit_rates(X[~inside], y[~inside])))
    return pd.concat(parts).loc[X.index]


def encode(X, rates):
    """Swap each category for its train fraud rate. Unseen/missing -> overall rate."""
    X = X.copy()
    for col, rate in rates.items():
        if col != "_prior":
            X[col] = X[col].map(rate).astype("float64").fillna(rates["_prior"])
    return X.astype("float32")    # halves memory vs float64


# ---------------------------------------------------------------------------
# Step 3: Train + tune on validation
# ---------------------------------------------------------------------------
def train_and_tune(X_train, y_train, X_val, y_val):
    best_model, best_score, best_params = None, -1, None
    check = X_train.sample(n=min(TRAIN_CHECK_ROWS, len(X_train)), random_state=0).index

    for params in PARAM_GRID:
        start = time.time()
        model = RandomForestClassifier(**{**BASE_PARAMS, **params})
        model.fit(X_train, y_train)

        val_score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        train_score = average_precision_score(y_train.loc[check], model.predict_proba(X_train.loc[check])[:, 1])
        print(f"  {params}  train PR-AUC = {train_score:.4f}   validation PR-AUC = {val_score:.4f}"
              f"   ({(time.time() - start) / 60:.1f} min)")
        if val_score > best_score:
            best_model, best_score, best_params = model, val_score, params
        else:
            del model   # free memory before the next run

    print(f"Best: {best_params}")
    return best_model


def save_feature_importance(model, feature_names):
    """Chart of the features the forest relied on most (compare with LightGBM's chart)."""
    importance = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    top = importance.tail(20)

    RESULTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index, top.values)
    ax.set(title=f"{MODEL_NAME}: top 20 features", xlabel="Importance (mean decrease in impurity)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"feature_importance_{MODEL_NAME}.png", dpi=120)
    plt.close(fig)

    print("\nTop 10 features:")
    print(importance.tail(10)[::-1].to_string())


# ---------------------------------------------------------------------------
# Step 4 + 5: Score and save
# ---------------------------------------------------------------------------
def main():
    print("Loading splits...")
    X_train, y_train, X_val, y_val = load_data()
    rates = fit_rates(X_train, y_train)                 # all of train -> used for val/test
    X_train, X_val = encode_out_of_fold(X_train, y_train), encode(X_val, rates)

    print("Training and tuning...")
    model = train_and_tune(X_train, y_train, X_val, y_val)
    model.category_rates_ = rates   # saved inside the .joblib so evaluate_models.py encodes test the same way
    save_feature_importance(model, X_train.columns)

    # Forests are big on disk (can be 1 GB+); compress=3 shrinks it. models/ should be in .gitignore.
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{MODEL_NAME}.joblib", compress=3)
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")
    print(f"Score it with: python evaluate_models.py {MODEL_NAME}")


if __name__ == "__main__":
    main()
