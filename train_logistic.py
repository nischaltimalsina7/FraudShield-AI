"""
FraudShield AI - Model 1: Logistic Regression (baseline)

This file is also the TEMPLATE for the other models. Every model file:
    1. loads the same splits          (prepare_data.load_split)
    2. prepares features for its model
    3. trains on train, tunes on val
    4. scores val and test             (evaluate.evaluate)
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

from evaluate import evaluate
from prepare_data import load_split

MODEL_NAME = "logistic"
MODEL_DIR = Path("models")

# Set to a number (e.g. 2_000_000) to train on a random subset if memory runs out
MAX_TRAIN_ROWS = 2000000

# Settings to try. C controls how simple the model is (smaller = simpler).
C_VALUES = [0.01, 0.1, 1.0]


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
def build_model(numeric_cols, categorical_cols, C):
    """Logistic Regression needs:
    - numbers SCALED (so a $50,000 income doesn't outweigh a 0/1 flag)
    - categories ONE-HOT encoded (each category becomes its own 0/1 column)

    Putting these in a Pipeline means the scaler/encoder are fit on TRAIN only
    and then applied unchanged to val/test - no data leakage.
    """
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])
    model = LogisticRegression(
        C=C,
        class_weight="balanced",  # fraud is rare -> make each fraud case count more
        max_iter=1000,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


# ---------------------------------------------------------------------------
# Step 3: Train + tune on validation
# ---------------------------------------------------------------------------
def train_and_tune(X_train, y_train, X_val, y_val):
    numeric_cols = X_train.select_dtypes(exclude="category").columns.tolist()
    categorical_cols = X_train.select_dtypes(include="category").columns.tolist()

    best_model, best_score, best_C = None, -1, None
    for C in C_VALUES:
        model = build_model(numeric_cols, categorical_cols, C)
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_prob)   # PR-AUC on validation
        print(f"  C={C:<6} validation PR-AUC = {score:.4f}")
        if score > best_score:
            best_model, best_score, best_C = model, score, C

    print(f"Best C = {best_C}")
    return best_model


# ---------------------------------------------------------------------------
# Step 4 + 5: Score and save
# ---------------------------------------------------------------------------
def main():
    print("Loading splits...")
    X_train, y_train, X_val, y_val, meta_val, X_test, y_test, meta_test = load_data()

    print("Training and tuning...")
    model = train_and_tune(X_train, y_train, X_val, y_val)

    evaluate(MODEL_NAME, "val", y_val, model.predict_proba(X_val)[:, 1], meta_val)
    evaluate(MODEL_NAME, "test", y_test, model.predict_proba(X_test)[:, 1], meta_test)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{MODEL_NAME}.joblib")
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")


if __name__ == "__main__":
    main()
