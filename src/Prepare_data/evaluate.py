"""
FraudShield AI - Shared Evaluation

Every model file calls evaluate() so all models are scored the SAME way.

    from Preparing_data.evaluate import evaluate
    evaluate("logistic", "test", y_test, test_probs, meta_test)

Saves:
    results/metrics_<model>_<split>.json      small - commit to GitHub
    results/curves_<model>_<split>.png        small - commit to GitHub
    predictions/<model>_<split>.parquet       large - do NOT commit (.gitignore)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
PREDICTIONS_DIR = Path(__file__).resolve().parents[1] / "predictions"

# Starting thresholds for the decision system (decision.py will tune these)
VERIFY_AT = 0.75
DENY_AT = 0.9


def evaluate(model_name, split, y_true, y_prob, meta=None, threshold=0.5):
    """Score one model on one split and save the results.

    model_name : short name, e.g. "logistic", "random_forest", "lightgbm"
    split      : "val" or "test"
    y_true     : real answers (0/1)
    y_prob     : model's fraud probability for each transaction (0 to 1)
    meta       : optional id/date/amount columns, saved with the predictions
    threshold  : probability above which we call it fraud (for precision/recall)
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Approve / Verify / Deny buckets with the starting thresholds
    decision = np.select([y_prob >= DENY_AT, y_prob >= VERIFY_AT], ["deny", "verify"], "approve")
    buckets = {}
    for d in ["approve", "verify", "deny"]:
        in_bucket = decision == d
        buckets[d] = {
            "transactions": int(in_bucket.sum()),
            "fraud": int(y_true[in_bucket].sum()),
            "real_customers": int((y_true[in_bucket] == 0).sum()),
        }

    metrics = {
        "model": model_name,
        "split": split,
        "rows": int(len(y_true)),
        "fraud_cases": int(y_true.sum()),
        # Threshold-free scores (how well the model RANKS fraud above normal)
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),  # best single number for rare fraud
        # Scores at one threshold
        "threshold": threshold,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "decision_buckets": buckets,
        # Same yardstick for every model (see _operating_points)
        **_operating_points(y_true, y_prob),
    }

    _print_summary(metrics)
    _save(metrics, y_true, y_prob, meta)
    _plot_curves(model_name, split, y_true, y_prob)
    return metrics


def _operating_points(y_true, y_prob, catch=0.85, min_precision=0.90):
    """Two numbers that mean the same thing for every model, whatever its score scale.

    The fixed 0.5 / 0.75 / 0.9 cutoffs are NOT comparable: LightGBM's scores sit low,
    Logistic Regression's (class_weight=balanced) sit high, so the same cutoff means
    something different for each. These instead ask the business questions directly:
      - to catch 85% of fraud, how many real customers get flagged?
      - while staying >= 90% precise, how much fraud can be flagged?
    Reported on whatever split you pass in (like PR-AUC). The thresholds you actually
    USE must still come from validation: that's decision.py's job.
    """
    order = np.argsort(-y_prob, kind="stable")
    caught = np.cumsum(y_true[order])
    flagged = np.arange(1, len(order) + 1)
    total = max(int(y_true.sum()), 1)
    k = int(np.searchsorted(caught, np.ceil(catch * total)))      # rows needed to reach the target
    precise = np.where(caught / flagged >= min_precision)[0]
    return {
        f"real_flagged_to_catch_{int(catch * 100)}pct": int(flagged[k] - caught[k]) if k < len(order) else None,
        f"recall_at_{int(min_precision * 100)}pct_precision": float(caught[precise.max()] / total) if len(precise) else 0.0,
    }


def _print_summary(m):
    cm = m["confusion_matrix"]
    print(f"\n===== {m['model']} on {m['split']} =====")
    print(f"rows: {m['rows']:,}   fraud cases: {m['fraud_cases']:,}")
    print(f"ROC-AUC: {m['roc_auc']:.4f}   PR-AUC: {m['pr_auc']:.4f}")
    print(f"At threshold {m['threshold']}:  precision {m['precision']:.3f}   "
          f"recall {m['recall']:.3f}   F1 {m['f1']:.3f}")
    print(f"  caught fraud (TP): {cm['tp']:,}    missed fraud (FN): {cm['fn']:,}")
    print(f"  false alarms (FP): {cm['fp']:,}    correct normal (TN): {cm['tn']:,}")
    print(f"Comparable across models:  real customers flagged to catch 85% of fraud: "
          f"{m['real_flagged_to_catch_85pct']:,}   fraud caught at >= 90% precision: "
          f"{m['recall_at_90pct_precision']:.1%}")
    print(f"Decision buckets (fixed verify >= {VERIFY_AT}, deny >= {DENY_AT}; NOT comparable across "
          f"models, real thresholds come from decision.py):")
    for name, b in m["decision_buckets"].items():
        print(f"  {name:<8} {b['transactions']:>10,} transactions   "
              f"{b['fraud']:>7,} fraud   {b['real_customers']:>10,} real customers")


def _save(metrics, y_true, y_prob, meta):
    RESULTS_DIR.mkdir(exist_ok=True)
    PREDICTIONS_DIR.mkdir(exist_ok=True)
    name = f"{metrics['model']}_{metrics['split']}"

    with open(RESULTS_DIR / f"metrics_{name}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    preds = pd.DataFrame({"is_fraud": y_true, "fraud_prob": y_prob})
    if meta is not None:
        preds = pd.concat([meta.reset_index(drop=True), preds], axis=1)
    preds.to_parquet(PREDICTIONS_DIR / f"{name}.parquet", index=False)


def _plot_curves(model_name, split, y_true, y_prob):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax1.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
    ax1.plot([0, 1], [0, 1], "--", color="gray", label="random guess")
    ax1.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate (recall)")
    ax1.legend()

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ax2.plot(recall, precision, label=f"PR-AUC = {average_precision_score(y_true, y_prob):.3f}")
    ax2.axhline(y_true.mean(), linestyle="--", color="gray", label="random guess")
    ax2.set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
    ax2.legend()

    fig.suptitle(f"{model_name} ({split})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"curves_{model_name}_{split}.png", dpi=120)
    plt.close(fig)
