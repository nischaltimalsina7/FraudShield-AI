"""
FraudShield AI - Score saved models (no training)

Loads each model from models/ and scores val + test with evaluate(), so you can
see the numbers again without retraining. Writes the same results/ and
predictions/ files the train scripts used to write.

Run from src/ (after training):
    python evaluate_models.py                       all saved models
    python evaluate_models.py lightgbm transformer  just these
    python evaluate_models.py ensemble              just re-blend the saved predictions
"ensemble" runs last and uses whatever transformer/logistic/lightgbm predictions are saved.
"""

import importlib
import sys
from pathlib import Path

import joblib
import numpy as np

from Prepare_data.evaluate import evaluate
from Prepare_data.prepare_data import load_split

MODEL_DIR = Path("models")


def score_logistic(X):
    return joblib.load(MODEL_DIR / "logistic.joblib").predict_proba(X)[:, 1]


def score_lightgbm(X):
    return joblib.load(MODEL_DIR / "lightgbm.joblib").predict_proba(X)[:, 1]


def score_random_forest(X):
    from train_random_forest import encode
    model = joblib.load(MODEL_DIR / "random_forest.joblib")
    return model.predict_proba(encode(X, model.category_rates_))[:, 1]


def score_kmeans(X):
    from train_clustering import TIME_TRENDING, distance_to_nearest_center, to_percentile
    saved = joblib.load(MODEL_DIR / "kmeans.joblib")
    cols = [c for c in X.select_dtypes(exclude="category").columns if c not in TIME_TRENDING]
    return to_percentile(distance_to_nearest_center(saved["model"], X[cols]), saved["train_dist_sorted"])


def score_isolation_forest(X):
    iso = importlib.import_module("train_isolation-forest")   # hyphen in the file name
    from train_clustering import TIME_TRENDING, to_percentile
    saved = joblib.load(MODEL_DIR / "isolation_forest.joblib")
    cols = [c for c in X.select_dtypes(exclude="category").columns if c not in TIME_TRENDING]
    return to_percentile(iso.anomaly_score(saved["model"], X[cols]), saved["train_scores_sorted"])


def score_lof(X):
    from train_clustering import TIME_TRENDING, to_percentile
    from train_lof import anomaly_score
    saved = joblib.load(MODEL_DIR / "lof.joblib")
    cols = [c for c in X.select_dtypes(exclude="category").columns if c not in TIME_TRENDING]
    return to_percentile(anomaly_score(saved["model"], X[cols]), saved["train_scores_sorted"])


def score_transformer(X):
    import torch
    from train_transformer import TabularTransformer, get_device, predict_proba
    ckpt = torch.load(MODEL_DIR / "transformer.pt", map_location="cpu")
    prep = joblib.load(MODEL_DIR / "transformer_preprocessor.joblib")
    p, device = ckpt["params"], get_device()

    model = TabularTransformer(ckpt["n_numeric"], ckpt["cardinalities"], p["d_model"], p["n_layers"],
                               p["n_heads"], p["ff_mult"], p["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    # Same steps as train_transformer.Preprocessor.transform
    x_num = prep["quantile"].transform(X[prep["numeric_cols"]].astype("float32")).astype("float32")
    x_cat = np.stack([X[c].cat.codes.to_numpy() + 1 for c in prep["categorical_cols"]], axis=1)
    return predict_proba(model, torch.from_numpy(x_num), torch.from_numpy(x_cat.astype("int64")), device)


SCORERS = {
    "logistic": score_logistic,
    "lightgbm": score_lightgbm,
    "random_forest": score_random_forest,
    "kmeans": score_kmeans,
    "isolation_forest": score_isolation_forest,
    "lof": score_lof,
    "transformer": score_transformer,
}
FILES = {"transformer": "transformer.pt"}

# The ensemble has no model of its own: it blends the OTHER models' saved
# predictions, so it runs last, after they've been rescored.
POST_STEPS = {"ensemble"}

def main():
    names = sys.argv[1:] or [m for m in SCORERS if (MODEL_DIR / FILES.get(m, f"{m}.joblib")).exists()] + ["ensemble"]
    unknown = set(names) - set(SCORERS) - POST_STEPS
    if unknown:
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}. Choose from: {', '.join([*SCORERS, *POST_STEPS])}")

    run_ensemble = "ensemble" in names
    names = [n for n in names if n not in POST_STEPS]

    splits = {}
    if names:
        print("Loading val + test...")
        splits = {s: load_split(s) for s in ["val", "test"]}

    for name in names:
        for split, (X, y, meta) in splits.items():
            scores = SCORERS[name](X)
            evaluate(name, split, y, scores, meta)
            if name in ("isolation_forest", "lof"):
                importlib.import_module("train_isolation-forest").fraud_in_most_unusual(y, scores)

    if run_ensemble:
        import make_ensemble
        print("\n===== ensemble (blend of saved predictions) =====")
        make_ensemble.main()


if __name__ == "__main__":
    main()
