"""
FraudShield AI - Model 1: Logistic Regression (baseline)

This file is also the TEMPLATE for the other models. Every model file:
    1. loads the same splits          (prepare_data.load_split)
    2. prepares features for its model
    3. trains on train, tunes on val
    4. (scoring is separate: python evaluate_models.py)
    5. saves the model                 (models/)

Run from the project folder:
    python src/train_logistic.py
"""

from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from Prepare_data.prepare_data import load_split
from itertools import product


MODEL_NAME = "logistic"
MODEL_DIR = Path(__file__).resolve().parent / "models"

# Keep ALL training fraud + this many random normal transactions.
# The old MAX_TRAIN_ROWS = 2M random rows kept only ~2,850 of the 10,343 fraud cases
# (28%). Fraud is the rare class, so throwing away 72% of it threw away most of what
# the model could learn. Normal rows are cheap to drop, fraud rows are not.
# class_weight="balanced" re-balances anyway, so the sampling ratio doesn't skew it.
NORMAL_ROWS = 2_000_000
SEED = 42

# Settings to try. alpha = regularization strength (bigger = simpler model).
# sklearn 1.10 deprecated C; alpha = 1 / C, so your old C=250 is alpha=0.004.
ALPHA_VALUES = [0.004]
CLASS_WEIGHTS = ["balanced"]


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
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    print(f"normal : fraud = {neg / pos:.0f} : 1   -> 'balanced' makes fraud count ~{neg / pos:.0f}x")
    return X_train, y_train, X_val, y_val


# ---------------------------------------------------------------------------
# Step 2: Model-specific preparation
# ---------------------------------------------------------------------------
def build_model(numeric_cols, categorical_cols, alpha, class_weight):
    """Logistic Regression needs:
    - numbers SCALED (so a $50,000 income doesn't outweigh a 0/1 flag)
    - categories ONE-HOT encoded (each category becomes its own 0/1 column)

    Putting these in a Pipeline means the scaler/encoder are fit on TRAIN only
    and then applied unchanged to val/test - no data leakage.
    :param MIN_FREQUENCY:
    """

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=None), categorical_cols), # values to try for min_frequency (10, 100, 1000, 10000).
    ])
    model = LogisticRegression(
        alpha=alpha,                # = 1 / C  (C is deprecated in sklearn 1.10)
        class_weight=class_weight,  # fraud is rare, make each fraud case count more
        max_iter=1000,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


# ---------------------------------------------------------------------------
# Step 3: Train + tune on validation
# ---------------------------------------------------------------------------
def train_and_tune(X_train, y_train, X_val, y_val):
    numeric_cols = X_train.select_dtypes(exclude="category").columns.tolist()
    categorical_cols = X_train.select_dtypes(include="category").columns.tolist()

    best_model, best_score, best_params = None, -1, None
    for alpha, cw in product(ALPHA_VALUES, CLASS_WEIGHTS):
        model = build_model(numeric_cols, categorical_cols, alpha, cw)
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_prob)   # PR-AUC on validation
        print(f"  alpha={alpha:<8} class_weight={cw!s:<16} validation PR-AUC = {score:.4f}")
        if score > best_score:
            best_model, best_score, best_params = model, score, (alpha, cw)

    print(f"Best alpha = {best_params[0]}, class_weight = {best_params[1]}")
    return best_model


# ---------------------------------------------------------------------------
# Step 4 + 5: Score and save
# ---------------------------------------------------------------------------
def main():
    print("Loading splits...")
    X_train, y_train, X_val, y_val = load_data()

    print("Training and tuning...")
    model = train_and_tune(X_train, y_train, X_val, y_val)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{MODEL_NAME}.joblib")
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")
    print(f"Score it with: python evaluate_models.py {MODEL_NAME}")


if __name__ == "__main__":
    main()
