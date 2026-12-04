"""
FraudShield AI - Ensemble: combine LightGBM + Transformer

The two models learn in different ways (trees vs attention), so averaging them
beats either one alone. Their probabilities are on different scales, so each
model's score is first turned into a PERCENTILE ("higher than X% of validation
transactions"), then the percentiles are averaged:

    ensemble score = weight * lightgbm_percentile + (1 - weight) * transformer_percentile

The percentile mapping is built from the VALIDATION predictions and reused
unchanged for test, so test is still an honest check.
The weight is chosen on validation (see WEIGHTS / CHOOSE_BY below).

Input:  predictions/lightgbm_{val,test}.parquet, predictions/transformer_{val,test}.parquet
Output: predictions/ensemble_{val,test}.parquet + results/metrics_ensemble_*.json (via evaluate)
        models/ensemble.joblib (what simulate.py needs to rebuild the score)

Run from the project folder (after training both models):
    python src/make_ensemble.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from decision import bucket_stats, choose_thresholds
from Prepare_data.evaluate import evaluate

PREDICTIONS_DIR = Path("predictions")
MODEL_DIR = Path("models")
MODEL_A, MODEL_B = "lightgbm", "transformer"
WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]   # share of MODEL_A to try

# How to pick the weight (on VALIDATION only):
#   "pr_auc"   best ranking overall (what you used before: 0.75 won)
#   "bothered" fewest real customers verified/denied at decision.py's goals
#              (85% fraud stopped, deny >= 90% fraud) - matches the business goal
CHOOSE_BY = "bothered"


def load(model, split):
    return pd.read_parquet(PREDICTIONS_DIR / f"{model}_{split}.parquet")


def to_percentile(probs, val_sorted):
    """Share of validation transactions this score is >= to (0 to 1)."""
    return np.searchsorted(val_sorted, probs, side="right") / len(val_sorted)


def load_merged(split, val_sorted):
    """Both models' predictions for one split, as percentiles, matched on transaction id."""
    a, b = load(MODEL_A, split), load(MODEL_B, split)
    merged = a.merge(b[["id", "fraud_prob"]], on="id", suffixes=("_a", "_b"))
    assert len(merged) == len(a) == len(b), "The two prediction files don't contain the same transactions"
    pct_a = to_percentile(merged["fraud_prob_a"].to_numpy(), val_sorted[MODEL_A])
    pct_b = to_percentile(merged["fraud_prob_b"].to_numpy(), val_sorted[MODEL_B])
    meta = merged.drop(columns=["is_fraud", "fraud_prob_a", "fraud_prob_b"])
    return merged["is_fraud"].to_numpy(), pct_a, pct_b, meta


def search_weights(y, pct_a, pct_b):
    """Try every weight on VALIDATION and return the best one by CHOOSE_BY."""
    print(f"{MODEL_A} weight   val PR-AUC   real customers bothered at decision.py's goals")
    results = []
    for w in WEIGHTS:
        score = w * pct_a + (1 - w) * pct_b
        verify_at, deny_at = choose_thresholds(y, score)
        bothered = bucket_stats(y, score, verify_at, deny_at)["real_bothered"]
        pr_auc = average_precision_score(y, score)
        results.append((w, pr_auc, bothered))
        print(f"   {w:>4.2f}         {pr_auc:.4f}       {bothered:>7,}")

    if CHOOSE_BY == "pr_auc":
        best = max(results, key=lambda r: r[1])
    else:
        best = min(results, key=lambda r: r[2])
    print(f"Chosen weight (by {CHOOSE_BY}): {best[0]:.2f}\n")
    return best[0]


def main():
    # Percentile mapping for each model, built from VALIDATION only
    val_sorted = {m: np.sort(load(m, "val")["fraud_prob"].to_numpy()) for m in (MODEL_A, MODEL_B)}

    # Choose the weight on validation
    y, pct_a, pct_b, _ = load_merged("val", val_sorted)
    weight = search_weights(y, pct_a, pct_b)

    # Score val and test with that one weight
    for split in ["val", "test"]:
        y, pct_a, pct_b, meta = load_merged(split, val_sorted)
        evaluate("ensemble", split, y, weight * pct_a + (1 - weight) * pct_b, meta)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"models": [MODEL_A, MODEL_B], "weight": weight, "val_sorted": val_sorted},
                MODEL_DIR / "ensemble.joblib")
    print(f"\nSaved {MODEL_DIR / 'ensemble.joblib'}")


if __name__ == "__main__":
    main()
