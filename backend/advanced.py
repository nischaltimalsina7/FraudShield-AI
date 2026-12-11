"""
Saul's models (src/) served live by the API.

These models use 47 features, including card-history features such as
seconds_since_last_txn, txns_last_24h and new_merchant_for_card. A single
form entry can't supply that history, so the API scores a REAL transaction
from the test split (data/splits/test.parquet, January 2019 onward) by its id.
The features come from that row and every model is run live on it.

Models:
    ensemble       weighted blend of transformer + logistic + lightgbm log-odds
    transformer    tabular transformer (PyTorch, runs on CPU here)
    logistic       logistic regression
    lightgbm       LightGBM
    random_forest  random forest with category fraud-rate encoding
    isolation_forest, kmeans   unsupervised, scored as training percentiles

Each model has its own APPROVE / VERIFY / DENY thresholds, chosen on the
2018 validation set by src/decision.py (src/results/decision_thresholds.json).
"""

import importlib
import json
import sys
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODEL_DIR = SRC / "models"
THRESHOLDS_PATH = SRC / "results" / "decision_thresholds.json"
SPLIT_DIR = ROOT / "data" / "splits"

# The training code lives in src/ and imports its helpers as top-level modules
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ADVANCED_MODELS = [
    "ensemble",
    "transformer",
    "logistic",
    "lightgbm",
    "random_forest",
    "isolation_forest",
    "kmeans",
]

MODEL_LABELS = {
    "ensemble": "Ensemble (Transformer + Logistic + LightGBM)",
    "transformer": "Transformer",
    "logistic": "Logistic Regression (47 features)",
    "lightgbm": "LightGBM (47 features)",
    "random_forest": "Random Forest",
    "isolation_forest": "Isolation Forest (47 features)",
    "kmeans": "K-Means (47 features)",
}

_lock = threading.Lock()
_state = None


def _load_test_split():
    with open(SPLIT_DIR / "features.json") as f:
        features = json.load(f)
    columns = features["numeric"] + features["categorical"]
    df = pd.read_parquet(SPLIT_DIR / "test.parquet")
    df = df.set_index("id", drop=False)
    return df, columns


def _load_transformer():
    import torch
    from train_transformer import TabularTransformer

    ckpt = torch.load(MODEL_DIR / "transformer.pt", map_location="cpu")
    p = ckpt["params"]
    model = TabularTransformer(
        ckpt["n_numeric"], ckpt["cardinalities"], p["d_model"],
        p["n_layers"], p["n_heads"], p["ff_mult"], p["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    prep = joblib.load(MODEL_DIR / "transformer_preprocessor.joblib")
    return model, prep


def _load():
    """Load everything once, on the first request (takes ~10-20 s)."""
    global _state
    with _lock:
        if _state is not None:
            return _state

        missing = [
            name for name in [
                "ensemble.joblib", "logistic.joblib", "lightgbm.joblib",
                "transformer.pt", "transformer_preprocessor.joblib",
            ]
            if not (MODEL_DIR / name).exists()
        ]
        if missing or not THRESHOLDS_PATH.exists() or not (SPLIT_DIR / "test.parquet").exists():
            raise RuntimeError(
                "Saul's models are unavailable. Missing: "
                + ", ".join(missing + [
                    str(p.relative_to(ROOT)) for p in (THRESHOLDS_PATH, SPLIT_DIR / "test.parquet")
                    if not p.exists()
                ])
            )

        from train_clustering import TIME_TRENDING

        test, columns = _load_test_split()

        with open(THRESHOLDS_PATH) as f:
            thresholds = json.load(f)["thresholds"]

        models = {
            "logistic": joblib.load(MODEL_DIR / "logistic.joblib"),
            "lightgbm": joblib.load(MODEL_DIR / "lightgbm.joblib"),
            "transformer": _load_transformer(),
            "ensemble": joblib.load(MODEL_DIR / "ensemble.joblib"),
        }
        for optional in ["random_forest", "isolation_forest", "kmeans"]:
            path = MODEL_DIR / f"{optional}.joblib"
            if path.exists():
                models[optional] = joblib.load(path)

        _state = {
            "test": test,
            "columns": columns,
            "thresholds": thresholds,
            "models": models,
            "time_trending": TIME_TRENDING,
        }
        return _state


# ---------------------------------------------------------------------------
# Scoring (same steps as src/evaluate_models.py)
# ---------------------------------------------------------------------------
def _score_transformer(model_and_prep, X):
    import torch

    model, prep = model_and_prep
    x_num = prep["quantile"].transform(X[prep["numeric_cols"]].astype("float32")).astype("float32")
    x_cat = np.stack([X[c].cat.codes.to_numpy() + 1 for c in prep["categorical_cols"]], axis=1)
    with torch.no_grad():
        logits = model(torch.from_numpy(x_num), torch.from_numpy(x_cat.astype("int64")))
    return torch.sigmoid(logits).numpy().astype("float64")


def _score_random_forest(model, X):
    from train_random_forest import encode
    return model.predict_proba(encode(X, model.category_rates_))[:, 1]


def _numeric_cols(X, time_trending):
    return [c for c in X.select_dtypes(exclude="category").columns if c not in time_trending]


def _percentile(values, sorted_train):
    return np.searchsorted(sorted_train, values) / len(sorted_train)


def _score_isolation_forest(saved, X, time_trending):
    iso = importlib.import_module("train_isolation-forest")
    raw = iso.anomaly_score(saved["model"], X[_numeric_cols(X, time_trending)])
    return _percentile(raw, saved["train_scores_sorted"])


def _score_kmeans(saved, X, time_trending):
    dist = saved["model"].transform(X[_numeric_cols(X, time_trending)]).min(axis=1)
    return _percentile(dist, saved["train_dist_sorted"])


def _blend(bundle, probs):
    score = 0.0
    for m in bundle["models"]:
        p = float(np.clip(probs[m], 1e-7, 1 - 1e-7))
        z = (np.log(p / (1 - p)) - bundle["scalers"][m][0]) / bundle["scalers"][m][1]
        score += bundle["weights"][m] * z
    return float(1 / (1 + np.exp(-score)))


def _decide(score, model, thresholds):
    t = thresholds.get(model)
    if t is None:
        return None, None, None
    verify_at, deny_at = float(t["verify_at"]), float(t["deny_at"])
    if score >= deny_at:
        decision = "DENY"
    elif score >= verify_at:
        decision = "VERIFY"
    else:
        decision = "APPROVE"
    return decision, verify_at, (None if np.isinf(deny_at) else deny_at)


def score_rows(X, state=None):
    """Score a DataFrame of test-split feature rows with every loaded model."""
    state = state or _load()
    models, tt = state["models"], state["time_trending"]

    probs = {
        "transformer": _score_transformer(models["transformer"], X),
        "logistic": models["logistic"].predict_proba(X)[:, 1],
        "lightgbm": models["lightgbm"].predict_proba(X)[:, 1],
    }
    if "random_forest" in models:
        probs["random_forest"] = _score_random_forest(models["random_forest"], X)
    if "isolation_forest" in models:
        probs["isolation_forest"] = _score_isolation_forest(models["isolation_forest"], X, tt)
    if "kmeans" in models:
        probs["kmeans"] = _score_kmeans(models["kmeans"], X, tt)

    bundle = models["ensemble"]
    probs["ensemble"] = np.array([
        _blend(bundle, {m: probs[m][i] for m in bundle["models"]}) for i in range(len(X))
    ])
    return probs


def predict_advanced(transaction_id: int):
    """Run Saul's models live on one real test transaction."""
    state = _load()
    test = state["test"]

    if transaction_id not in test.index:
        raise ValueError(
            f"Transaction {transaction_id} is not in the 2019 test split, "
            "so its card history features are unknown."
        )

    row = test.loc[[transaction_id]]
    X = row[state["columns"]]
    probs = score_rows(X, state)

    results = {}
    for name in ADVANCED_MODELS:
        if name not in probs:
            continue
        score = float(probs[name][0])
        decision, verify_at, deny_at = _decide(score, name, state["thresholds"])
        results[name] = {
            "label": MODEL_LABELS[name],
            "risk_score": score,
            "verify_at": verify_at,
            "deny_at": deny_at,
            "decision": decision,
            "is_fraud": decision in ("VERIFY", "DENY"),
        }

    final = results["ensemble"]
    return {
        "strategy": "ensemble",
        "transaction_id": int(transaction_id),
        "decision": final["decision"],
        "risk_score": final["risk_score"],
        "verify_at": final["verify_at"],
        "deny_at": final["deny_at"],
        "reason": (
            "Ensemble score is at or above the deny threshold."
            if final["decision"] == "DENY" else
            "Ensemble score is in the verify band."
            if final["decision"] == "VERIFY" else
            "Ensemble score is below the verify threshold."
        ),
        "models": results,
    }


def test_transaction(transaction_id: int):
    """Hybrid-model input fields (and the label) for one test transaction."""
    state = _load()
    test = state["test"]
    if transaction_id not in test.index:
        raise ValueError(f"Transaction {transaction_id} is not in the 2019 test split.")
    return test.loc[transaction_id]


def is_ready():
    return _state is not None


HYBRID_FIELDS = [
    "amount", "hour", "day_of_week", "month", "is_foreign", "is_refund",
    "card_expired", "has_chip", "card_type", "card_brand", "mcc", "use_chip",
    "merchant_state", "current_age", "yearly_income", "total_debt",
    "credit_score", "num_credit_cards",
]
_TEXT_FIELDS = {"card_type", "card_brand", "use_chip", "merchant_state"}


def hybrid_fields(transaction_id: int):
    """The 18 fields the hybrid models need, taken from the same test row."""
    row = test_transaction(transaction_id)
    out = {}
    for field in HYBRID_FIELDS:
        value = row[field]
        if field in _TEXT_FIELDS:
            out[field] = str(value)
        elif field == "mcc":
            out[field] = int(str(value)) if str(value).isdigit() else 0
        elif field in ("amount", "current_age", "yearly_income", "total_debt", "credit_score"):
            out[field] = float(value)
        else:
            out[field] = int(value)
    info = {
        "transaction_id": int(transaction_id),
        "date": str(row["date"]),
        "is_fraud": int(row["is_fraud"]),
    }
    return out, info


def random_test_id(fraud: bool, seed=None):
    state = _load()
    test = state["test"]
    pool = test.index[test["is_fraud"].to_numpy() == int(fraud)]
    rng = np.random.default_rng(seed)
    return int(pool[rng.integers(len(pool))])
