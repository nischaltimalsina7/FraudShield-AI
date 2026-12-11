"""
FraudShield AI - Decision System: choose Approve / Verify / Deny thresholds

Every model's scores are on a different scale (Logistic Regression's are inflated,
LightGBM's are low, K-Means / Isolation Forest are percentiles), so each model
needs ITS OWN pair of thresholds. This file finds them automatically on the
VALIDATION predictions, using business goals you set below, then reports how
the same thresholds do on TEST.

    score >= DENY_AT                -> DENY     (block the transaction)
    VERIFY_AT <= score < DENY_AT    -> VERIFY   (ask the customer to confirm)
    score < VERIFY_AT               -> APPROVE

Input:  predictions/<model>_val.parquet and predictions/<model>_test.parquet
        (written by evaluate() when you train each model)
Output: results/decision_thresholds.json   (used by simulate.py)
        results/decision_summary.csv       (table for the report)

Run from the project folder (after training the models):
    python src/decision.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS_DIR = Path("predictions")
RESULTS_DIR = Path("results")

# Models to compare (skipped if their prediction files don't exist yet)
MODELS = ["ensemble", "lightgbm", "transformer", "logistic", "random_forest", "kmeans", "isolation_forest", "lof"]

# ---------------------------------------------------------------------------
# Business goals - change these to change the trade-off
# ---------------------------------------------------------------------------
# DENY must be trustworthy: at least this share of denied transactions must be real fraud.
DENY_MIN_PRECISION = 0.90

# Verify + Deny together must stop at least this share of all fraud.
# The script picks the HIGHEST verify threshold that reaches it, which means
# the FEWEST real customers asked to verify.
TARGET_FRAUD_STOPPED = 0.85


# ---------------------------------------------------------------------------
# Threshold search
# ---------------------------------------------------------------------------
def cutoff_table(y, scores):
    """For every possible threshold, how many transactions / fraud cases score at or above it?

    Sort scores from highest to lowest. Taking the top k rows is the same as
    using threshold = the k-th highest score. Ties are kept together, because a
    threshold can't split transactions that have exactly the same score.
    """
    order = np.argsort(-scores, kind="stable")
    s, f = scores[order], y[order]
    group_end = np.r_[s[1:] != s[:-1], True]       # last row of each tied-score group
    k = np.arange(1, len(s) + 1)[group_end]         # rows at or above each threshold
    fraud = np.cumsum(f)[group_end]                 # fraud cases at or above it
    return s[group_end], k, fraud


def choose_thresholds(y, scores):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    thresholds, k, fraud = cutoff_table(y, scores)
    total_fraud = y.sum()

    # DENY_AT: the LOWEST threshold whose denials are still >= DENY_MIN_PRECISION fraud
    # (lowest = denies as much fraud as possible while staying trustworthy)
    ok = np.where(fraud / k >= DENY_MIN_PRECISION)[0]
    deny_at = float(thresholds[ok.max()]) if len(ok) else float("inf")   # inf = deny nothing

    # VERIFY_AT: the HIGHEST threshold that stops >= TARGET_FRAUD_STOPPED of fraud
    # (highest = fewest real customers bothered)
    reached = np.where(fraud / total_fraud >= TARGET_FRAUD_STOPPED)[0]
    verify_at = float(thresholds[reached.min()]) if len(reached) else float(thresholds[-1])

    # Verify can't start above deny (if deny alone reaches the target, there's no verify band)
    verify_at = min(verify_at, deny_at)
    return verify_at, deny_at


def bucket_stats(y, scores, verify_at, deny_at):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    deny = scores >= deny_at
    verify = (scores >= verify_at) & ~deny
    total_fraud = y.sum()
    flagged = verify | deny
    real_bothered = int((y[flagged] == 0).sum())
    return {
        "fraud_stopped": (y[deny].sum() + y[verify].sum()) / total_fraud,
        "fraud_approved": int(y[~deny & ~verify].sum()),
        "real_verified": int((y[verify] == 0).sum()),
        "real_denied": int((y[deny] == 0).sum()),
        "real_bothered": int((y[verify | deny] == 0).sum()),
        "deny_precision": y[deny].mean() if deny.any() else float("nan"),
        # Plain-English percentages (flagged = verify or deny)
        "accuracy": float(((flagged == 1) == (y == 1)).mean()),        # misleading alone - see report
        "accuracy_if_approve_all": float(1 - y.mean()),                 # the "do nothing" baseline
        "alerts_that_are_fraud": float(y[flagged].mean()) if flagged.any() else float("nan"),
        "real_approved_pct": float(1 - real_bothered / max((y == 0).sum(), 1)),
        "one_in_x_real_bothered": float((y == 0).sum() / real_bothered) if real_bothered else float("inf"),
    }


# ---------------------------------------------------------------------------
# Run for every model
# ---------------------------------------------------------------------------
def main():
    print(f"Goals: deny >= {DENY_MIN_PRECISION:.0%} fraud | stop >= {TARGET_FRAUD_STOPPED:.0%} of fraud\n")
    thresholds, rows = {}, []

    for name in MODELS:
        val_file = PREDICTIONS_DIR / f"{name}_val.parquet"
        test_file = PREDICTIONS_DIR / f"{name}_test.parquet"
        if not val_file.exists():
            print(f"  (skipping {name}: no {val_file})")
            continue

        val = pd.read_parquet(val_file, columns=["is_fraud", "fraud_prob"])
        verify_at, deny_at = choose_thresholds(val.is_fraud, val.fraud_prob)   # chosen on VALIDATION
        thresholds[name] = {"verify_at": verify_at, "deny_at": deny_at}

        splits = [("val", val)]
        if test_file.exists():
            splits.append(("test", pd.read_parquet(test_file, columns=["is_fraud", "fraud_prob"])))
        for split, df in splits:
            stats = bucket_stats(df.is_fraud, df.fraud_prob, verify_at, deny_at)
            rows.append({"model": name, "split": split, "verify_at": verify_at, "deny_at": deny_at, **stats})

    if not rows:
        print("No prediction files found - train some models first.")
        return

    summary = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / "decision_summary.csv", index=False)
    with open(RESULTS_DIR / "decision_thresholds.json", "w") as f:
        json.dump({"goals": {"deny_min_precision": DENY_MIN_PRECISION,
                             "target_fraud_stopped": TARGET_FRAUD_STOPPED},
                   "thresholds": thresholds}, f, indent=2)

    for split in ["val", "test"]:
        part = summary[summary.split == split].sort_values("real_bothered")
        if part.empty:
            continue
        print(f"===== {split.upper()} {'(thresholds chosen here)' if split == 'val' else '(same thresholds, honest check)'} =====")
        print(f"{'model':<18}{'verify_at':>11}{'deny_at':>11}{'fraud stopped':>15}{'fraud approved':>16}"
              f"{'real verified':>15}{'real denied':>13}{'deny = fraud':>14}")
        for r in part.itertuples():
            deny_txt = "none" if np.isinf(r.deny_at) else f"{r.deny_at:.4g}"
            prec_txt = "-" if np.isnan(r.deny_precision) else f"{r.deny_precision:.1%}"
            print(f"{r.model:<18}{r.verify_at:>11.4g}{deny_txt:>11}{r.fraud_stopped:>14.1%}{r.fraud_approved:>16,}"
                  f"{r.real_verified:>15,}{r.real_denied:>13,}{prec_txt:>14}")
        print()

    test_rows = summary[summary.split == "test"]
    if not test_rows.empty:
        print("===== PLAIN ENGLISH (test year 2019) =====")
        print("Accuracy = % of all transactions handled correctly. Approving EVERYTHING already scores "
              f"{test_rows.accuracy_if_approve_all.iloc[0]:.2%},\nso compare models on the other columns.\n")
        print(f"{'model':<18}{'accuracy':>10}{'fraud caught':>14}{'alerts that are fraud':>23}"
              f"{'real customers bothered':>26}")
        for r in test_rows.sort_values("real_bothered").itertuples():
            alerts = "-" if np.isnan(r.alerts_that_are_fraud) else f"{r.alerts_that_are_fraud:.0%}"
            bothered = "none" if np.isinf(r.one_in_x_real_bothered) else f"1 in {round(r.one_in_x_real_bothered):,}"
            print(f"{r.model:<18}{r.accuracy:>10.2%}{r.fraud_stopped:>14.0%}{alerts:>23}{bothered:>26}")
        print()

    best = summary[summary.split == "val"].sort_values("real_bothered").iloc[0]
    print(f"Fewest real customers bothered on validation: {best.model} "
          f"({best.real_bothered:,} bothered while stopping {best.fraud_stopped:.1%} of fraud)")
    print(f"\nSaved {RESULTS_DIR / 'decision_thresholds.json'} and {RESULTS_DIR / 'decision_summary.csv'}")


if __name__ == "__main__":
    main()
