"""
FraudShield AI - Model 4: Random Forest

Same structure as train_lightgbm.py:
    1. load the same splits             (prepare_data.load_split)
    2. prepare features for this model  (category columns -> numbers)
    3. train on train, tune on val
    4. score val and test               (evaluate.evaluate)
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
grid row, depending on your CPU. Lower MAX_TRAIN_ROWS / max_samples while experimenting.
"""

import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from Prepare_data.evaluate import evaluate
from Prepare_data.prepare_data import load_split

MODEL_NAME = "random_forest"
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

# Random Forest is memory-heavy. 2M rows works on most laptops; try None (all 7.2M) at the end.
MAX_TRAIN_ROWS = 2_000_000

# ---------------------------------------------------------------------------
# Settings to try (each dict = one training run). Best one on validation wins.
# Values here override BASE_PARAMS. Change one thing at a time.
# ---------------------------------------------------------------------------
# min_samples_leaf  smallest group a leaf can hold (like LightGBM's min_child_samples).
#                   Small = can learn rare fraud patterns, large = less overfitting.
PARAM_GRID = [
    {"min_samples_leaf": 5},                         # control
    {"min_samples_leaf": 5, "max_features": 0.3},    # ~15 features per split
    {"min_samples_leaf": 5, "max_features": 0.5},    # ~25 features per split
]

# Settings shared by every run
BASE_PARAMS = {
    "n_estimators": 300,                     # number of trees (more = steadier, slower)
    "max_depth": None,                       # None = grow until leaves are pure / hit min_samples_leaf
    "min_samples_leaf": 1,
    "max_features": "sqrt",                  # features considered at each split ("sqrt", 0.3, 0.5)
    "class_weight": "balanced_subsample",    # fraud weight recomputed inside each tree's sample
    "max_samples": 0.2,                      # each tree trains on 20% of the rows (big speed lever)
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
    X_val, y_val, meta_val = load_split("val")
    X_test, y_test, meta_test = load_split("test")

    if MAX_TRAIN_ROWS and len(X_train) > MAX_TRAIN_ROWS:
        X_train = X_train.sample(n=MAX_TRAIN_ROWS, random_state=42)
        y_train = y_train.loc[X_train.index]

    print(f"train: {len(X_train):,} rows, {y_train.sum():,} fraud")
    return X_train, y_train, X_val, y_val, meta_val, X_test, y_test, meta_test


# ---------------------------------------------------------------------------
# Step 2: Model-specific preparation
# ---------------------------------------------------------------------------
def encode(X):
    """scikit-learn's Random Forest can't read text categories, so each category
    becomes a number (ordinal encoding). This is safe for trees: they can still
    isolate one category with a couple of splits, and no scaling is needed.

    prepare_data.py gave every split the SAME category list, so 'mcc 5411' gets the
    same number in train, val and test. Missing values become -1.
    """
    X = X.copy()
    for col in X.columns:
        if isinstance(X[col].dtype, pd.CategoricalDtype):
            X[col] = X[col].cat.codes
        elif X[col].dtype == object:
            raise TypeError(f"Column '{col}' is text, not 'category'. Rerun prepare_data.py.")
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
    X_train, y_train, X_val, y_val, meta_val, X_test, y_test, meta_test = load_data()
    X_train, X_val, X_test = encode(X_train), encode(X_val), encode(X_test)

    print("Training and tuning...")
    model = train_and_tune(X_train, y_train, X_val, y_val)
    save_feature_importance(model, X_train.columns)

    evaluate(MODEL_NAME, "val", y_val, model.predict_proba(X_val)[:, 1], meta_val)
    evaluate(MODEL_NAME, "test", y_test, model.predict_proba(X_test)[:, 1], meta_test)

    # Forests are big on disk (can be 1 GB+); compress=3 shrinks it. models/ should be in .gitignore.
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{MODEL_NAME}.joblib", compress=3)
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")


if __name__ == "__main__":
    main()
