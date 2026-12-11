"""
FraudShield AI - Ensemble: blend Transformer + Logistic Regression + LightGBM

The models learn in different ways (attention vs a straight line vs trees), so
they make different mistakes, and a blend beats any one of them alone.

How the blend works:
    1. turn each model's probability into a log-odds score:  log(p / (1 - p))
    2. standardize it with the mean / std of that model's VALIDATION scores
       (so no model dominates just because its scores are on a wider scale)
    3. weighted average of the standardized scores, then squash back to 0-1

Why not percentiles (the old version)? Fraud lives in the top ~0.2% of scores.
As percentiles, every one of those rows is squashed to 0.998-1.000, so the blend
can't tell "a bit suspicious" from "certainly fraud" and the other model's vote
gets drowned out. Log-odds keep that difference. On the saved 12/11 predictions:
    percentile blend (old)      val PR-AUC 0.824  (weight 0.0 won = transformer alone)
    log-odds blend (this file)  val PR-AUC ~0.858

The standardizing numbers and the weights are chosen on VALIDATION only and
reused unchanged on test, so test stays an honest check.

Input:  predictions/<model>_{val,test}.parquet for every model in MODELS
Output: predictions/ensemble_{val,test}.parquet + results/metrics_ensemble_*.json (via evaluate)
        models/ensemble.joblib

Run from src/ (after training the models):
    python make_ensemble.py
Then:
    python decision.py
"""

import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from decision import bucket_stats, choose_thresholds
from Prepare_data.evaluate import evaluate

PREDICTIONS_DIR = Path("predictions")
MODEL_DIR = Path("models")
MODELS = ["transformer", "logistic", "lightgbm"]
WEIGHT_STEP = 0.1          # weights tried: every combination of 0.0, 0.1, ... 1.0 that adds up to 1

# How to pick the weights (on VALIDATION only):
#   "pr_auc"   best ranking overall. Smoother, less likely to chase noise. Default.
#   "bothered" fewest real customers verified/denied at decision.py's goals
#              (85% fraud stopped, deny >= 90% fraud). It's a count of a few hundred
#              rows, so it jumps around more between val and test.
CHOOSE_BY = "pr_auc"


def load(model, split):
    return pd.read_parquet(PREDICTIONS_DIR / f"{model}_{split}.parquet")


def log_odds(p):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def load_merged(split):
    """All models' predictions for one split, matched on transaction id."""
    frames = {m: load(m, split) for m in MODELS}
    merged = frames[MODELS[0]].rename(columns={"fraud_prob": f"prob_{MODELS[0]}"})
    for m in MODELS[1:]:
        merged = merged.merge(frames[m][["id", "fraud_prob"]].rename(columns={"fraud_prob": f"prob_{m}"}),
                              on="id")
    assert all(len(merged) == len(f) for f in frames.values()), \
        "The prediction files don't contain the same transactions - rescore them all with the current splits"
    return merged


def fit_scalers(val):
    """Mean / std of each model's VALIDATION log-odds."""
    scalers = {}
    for m in MODELS:
        z = log_odds(val[f"prob_{m}"])
        scalers[m] = (float(z.mean()), float(z.std()))
    return scalers


def standardized(merged, scalers):
    return {m: (log_odds(merged[f"prob_{m}"]) - scalers[m][0]) / scalers[m][1] for m in MODELS}


def blend(z, weights):
    score = sum(w * z[m] for m, w in zip(MODELS, weights))
    return 1 / (1 + np.exp(-score))     # back to 0-1 (same order, just readable)


def weight_grid():
    steps = np.round(np.arange(0, 1 + 1e-9, WEIGHT_STEP), 4)
    return [w for w in itertools.product(steps, repeat=len(MODELS)) if abs(sum(w) - 1) < 1e-6]


def search_weights(y, z):
    print(f"weights ({' / '.join(MODELS)})   val PR-AUC   real customers bothered")
    results = []
    for w in weight_grid():
        score = blend(z, w)
        verify_at, deny_at = choose_thresholds(y, score)
        bothered = bucket_stats(y, score, verify_at, deny_at)["real_bothered"]
        results.append((w, average_precision_score(y, score), bothered))

    key = (lambda r: -r[1]) if CHOOSE_BY == "pr_auc" else (lambda r: (r[2], -r[1]))
    results.sort(key=key)
    for w, pr, b in results[:10]:
        print(f"   {' / '.join(f'{x:.1f}' for x in w):<26} {pr:.4f}      {b:>7,}")
    for w, pr, b in sorted([r for r in results if max(r[0]) == 1.0], key=lambda r: -r[1]):
        print(f"   alone: {MODELS[int(np.argmax(w))]:<18} {pr:.4f}      {b:>7,}")

    best = results[0]
    print(f"Chosen weights (by {CHOOSE_BY}): {dict(zip(MODELS, (float(x) for x in best[0])))}\n")
    return best[0]


def main():
    val = load_merged("val")
    scalers = fit_scalers(val)
    weights = search_weights(val["is_fraud"].to_numpy(), standardized(val, scalers))

    for split in ["val", "test"]:
        merged = val if split == "val" else load_merged("test")
        score = blend(standardized(merged, scalers), weights)
        meta = merged.drop(columns=["is_fraud"] + [f"prob_{m}" for m in MODELS])
        evaluate("ensemble", split, merged["is_fraud"].to_numpy(), score, meta)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"models": MODELS, "weights": dict(zip(MODELS, (float(x) for x in weights))),
                 "scalers": scalers, "method": "weighted average of standardized log-odds"},
                MODEL_DIR / "ensemble.joblib")
    print(f"\nSaved {MODEL_DIR / 'ensemble.joblib'}")
    print("Next: python decision.py")


if __name__ == "__main__":
    main()
