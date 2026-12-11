"""
FraudShield AI - Model 3: LightGBM (gradient boosting)

Same structure as train_logistic.py:
    1. load the same splits          (prepare_data.load_split)
    2. prepare features for this model  (nothing needed - see below)
    3. train on train, tune on val
    4. (scoring is separate: python evaluate_models.py)
    5. save the model                 (models/)

Run from the project folder:
    python src/train_lightgbm.py
"""

import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score

from Prepare_data.prepare_data import load_split

MODEL_NAME = "lightgbm"
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

# Newer LightGBM versions warn that eval_set is renamed; eval_set still works in all versions
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

# LightGBM is fast, so all 7.2M rows usually work. Lower this if memory runs out.
MAX_TRAIN_ROWS = None

# ---------------------------------------------------------------------------
# Settings to try (each dict = one training run). Best one on validation wins.
# ---------------------------------------------------------------------------
# num_leaves        how complex each tree can be (bigger = more complex)
# scale_pos_weight  like class_weight: how much each fraud case counts try: 1, 5, 10, 50
# min_child_samples smallest group a tree is allowed to make (bigger = less overfitting) try: 20, 50, 100, 500
#	15, 31, 63, 127, 255	Higher = learns more detailed patterns, more risk of overfitting
PARAM_GRID = [
    {"num_leaves": 31, "min_child_samples": 50, "min_data_per_group": 20, "cat_smooth": 1},
]

# Settings shared by every run
BASE_PARAMS = {
    "n_estimators": 3000,        # maximum trees - early stopping picks the real number
    "learning_rate": 0.05,       # how big each correction step is (smaller = slower but steadier) Try: 0.1, 0.02, 0.05
    "subsample": 0.8,            # each tree sees a random 80% of rows...
    "subsample_freq": 1,
    "colsample_bytree": 0.7,     # ...and a random 80% of features (reduces overfitting)
    "reg_lambda": 1.0,           # small penalty on extreme values (like C in Logistic Regression)
    "n_jobs": -1,                # use all CPU cores
    "random_state": 42,
    "verbose": -1,
    # Only track PR-AUC. Without this LightGBM ALSO tracks binary_logloss, and
    # early stopping quits as soon as EITHER metric stalls. Log loss stalls early on
    # rare fraud, so training was being cut off at ~146 trees while PR-AUC was
    # still climbing. (Checked against LightGBM's early_stopping source.)
    "metric": "average_precision",
}
EARLY_STOPPING_ROUNDS = 100      # stop if validation PR-AUC hasn't improved for 100 trees try 50-200


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
def load_data():
    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("val")

    if MAX_TRAIN_ROWS and len(X_train) > MAX_TRAIN_ROWS:
        X_train = X_train.sample(n=MAX_TRAIN_ROWS, random_state=42)
        y_train = y_train.loc[X_train.index]

    print(f"train: {len(X_train):,} rows, {y_train.sum():,} fraud")
    return X_train, y_train, X_val, y_val


# ---------------------------------------------------------------------------
# Step 2: Model-specific preparation
# ---------------------------------------------------------------------------
# Nothing to do! Unlike Logistic Regression, LightGBM:
#   - does NOT need scaling (trees split on "amount > 500", the scale doesn't matter)
#   - does NOT need one-hot encoding (it reads pandas 'category' columns directly)
# prepare_data.py already gave every split the same categories, which LightGBM requires.


# ---------------------------------------------------------------------------
# Step 3: Train + tune on validation
# ---------------------------------------------------------------------------
def train_and_tune(X_train, y_train, X_val, y_val):
    best_model, best_score, best_params = None, -1, None

    for params in PARAM_GRID:
        model = lgb.LGBMClassifier(**BASE_PARAMS, **params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="average_precision",          # PR-AUC
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        print(f"  {params}  trees used: {model.best_iteration_:>4}   validation PR-AUC = {score:.4f}")
        if score > best_score:
            best_model, best_score, best_params = model, score, params

    print(f"Best: {best_params}")
    return best_model


def save_feature_importance(model, feature_names):
    """Chart of the features the model relied on most (great for the report)."""
    importance = pd.Series(
        model.booster_.feature_importance(importance_type="gain"), index=feature_names
    ).sort_values()
    top = importance.tail(20)

    RESULTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index, top.values)
    ax.set(title=f"{MODEL_NAME}: top 20 features", xlabel="Importance (total gain)")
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

    print("Training and tuning...")
    model = train_and_tune(X_train, y_train, X_val, y_val)
    save_feature_importance(model, X_train.columns)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{MODEL_NAME}.joblib")
    print(f"\nSaved model to {MODEL_DIR / MODEL_NAME}.joblib")
    print(f"Score it with: python evaluate_models.py {MODEL_NAME}")


if __name__ == "__main__":
    main()
