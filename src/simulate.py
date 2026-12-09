"""
FraudShield AI - Live Demo: Approve / Verify / Deny

Replays real 2019 TEST transactions (never seen during training or tuning) through
one model + the thresholds decision.py chose, as if they were arriving live.

Three modes:
    python src/simulate.py                      stream a mix of transactions, one by one
    python src/simulate.py --year               the whole 2019 test year: totals, money, per month
    python src/simulate.py --id 21345678        look up one transaction

Options:
    --model transformer    which model to use (any model decision.py has thresholds for)
    --rows 25              how many transactions to stream
    --fraud 5              how many of them are fraud (so the demo always has some action)
    --delay 0.4            seconds between transactions (0 = instant)
    --seed 7               change to get a different random mix

Input:  predictions/<model>_test.parquet     (written by evaluate() when the model was trained)
        results/decision_thresholds.json     (written by decision.py)
Output: results/simulation_<model>.json and results/simulation_<model>_monthly.png (--year mode)

Why replay saved scores instead of re-running the model? The scores in
predictions/<model>_test.parquet ARE the model's output on these transactions,
and replaying them works the same for every model (including the Transformer,
which needs PyTorch, and the ensemble, which needs two models). --check-live
re-scores the demo rows with the saved LightGBM model to prove the scores are real.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PREDICTIONS_DIR = Path("predictions")
RESULTS_DIR = Path("results")
MODEL_DIR = Path("models")
DEFAULT_MODEL = "transformer"     # fewest real customers bothered in decision.py

# Terminal colors (turned off with --no-color, e.g. if your terminal shows odd symbols)
COLORS = {"APPROVE": "\033[92m", "VERIFY": "\033[93m", "DENY": "\033[91m", "end": "\033[0m", "dim": "\033[2m"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_thresholds(model):
    path = RESULTS_DIR / "decision_thresholds.json"
    if not path.exists():
        raise SystemExit(f"{path} not found - run: python src/decision.py")
    with open(path) as f:
        all_thresholds = json.load(f)["thresholds"]
    if model not in all_thresholds:
        raise SystemExit(f"No thresholds for '{model}'. Available: {', '.join(all_thresholds)}")
    t = all_thresholds[model]
    return t["verify_at"], t["deny_at"]


def load_test(model):
    path = PREDICTIONS_DIR / f"{model}_test.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found - train the model first")
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df = df.sort_values("date").reset_index(drop=True)
    return df


def decide(scores, verify_at, deny_at):
    """The decision system itself: one score in, one action out."""
    scores = np.asarray(scores)
    return np.select([scores >= deny_at, scores >= verify_at], ["DENY", "VERIFY"], "APPROVE")


def paint(text, key, use_color):
    return f"{COLORS[key]}{text}{COLORS['end']}" if use_color else text


def field(row, col, fmt="{}", default="-"):
    """Read a column if the prediction file has it (meta columns are optional)."""
    return fmt.format(row[col]) if col in row.index and pd.notna(row[col]) else default


# ---------------------------------------------------------------------------
# Mode 1: stream transactions one by one
# ---------------------------------------------------------------------------
def pick_demo_rows(df, n_rows, n_fraud, seed):
    """A random mix of normal and fraud transactions, in time order."""
    fraud = df[df.is_fraud == 1]
    normal = df[df.is_fraud == 0]
    n_fraud = min(n_fraud, len(fraud), n_rows)
    rows = pd.concat([fraud.sample(n_fraud, random_state=seed),
                      normal.sample(n_rows - n_fraud, random_state=seed)])
    return rows.sort_values("date") if "date" in rows.columns else rows.sample(frac=1, random_state=seed)


def stream(df, model, verify_at, deny_at, args):
    rows = pick_demo_rows(df, args.rows, args.fraud, args.seed)
    rows = rows.assign(decision=decide(rows.fraud_prob, verify_at, deny_at))
    c = not args.no_color

    print(f"\nFraudShield AI - live demo   model: {model}   "
          f"verify if score >= {verify_at:.4g}, deny if score >= {deny_at:.4g}\n")
    header = f"{'date / time':<17}{'amount':>10}  {'where':<7}{'how':<20}{'score':>8}   {'decision':<9}{'actually':<10}"
    print(header)
    print("-" * len(header))

    for _, r in rows.iterrows():
        when = field(r, "date", "{:%Y-%m-%d %H:%M}")
        amount = field(r, "amount", "${:,.2f}")
        state = field(r, "merchant_state")
        chip = field(r, "use_chip")
        actual = "FRAUD" if r.is_fraud else "normal"
        right = (r.decision != "APPROVE") == bool(r.is_fraud)
        note = "" if right else ("  <- missed fraud" if r.is_fraud else "  <- real customer bothered")
        print(f"{when:<17}{amount:>10}  {state:<7}{chip[:19]:<20}{r.fraud_prob:>8.4f}   "
              f"{paint(f'{r.decision:<9}', r.decision, c)}{actual:<10}{paint(note, 'dim', c)}")
        time.sleep(args.delay)

    fraud = rows[rows.is_fraud == 1]
    real = rows[rows.is_fraud == 0]
    print(f"\nFraud stopped (verify or deny): {(fraud.decision != 'APPROVE').sum()} of {len(fraud)}")
    print(f"Real customers approved:        {(real.decision == 'APPROVE').sum()} of {len(real)}")
    return rows


# ---------------------------------------------------------------------------
# Mode 2: the whole test year
# ---------------------------------------------------------------------------
def whole_year(df, model, verify_at, deny_at):
    df = df.assign(decision=decide(df.fraud_prob, verify_at, deny_at))
    fraud, real = df[df.is_fraud == 1], df[df.is_fraud == 0]
    stopped = fraud.decision != "APPROVE"

    summary = {
        "model": model,
        "verify_at": verify_at,
        "deny_at": deny_at,
        "transactions": len(df),
        "fraud_cases": len(fraud),
        "approved": int((df.decision == "APPROVE").sum()),
        "verified": int((df.decision == "VERIFY").sum()),
        "denied": int((df.decision == "DENY").sum()),
        "fraud_stopped": int(stopped.sum()),
        "fraud_stopped_pct": float(stopped.mean()),
        "fraud_denied_outright": int((fraud.decision == "DENY").sum()),
        "real_verified": int((real.decision == "VERIFY").sum()),
        "real_denied": int((real.decision == "DENY").sum()),
        "real_approved_pct": float((real.decision == "APPROVE").mean()),
    }
    if "amount" in df.columns:
        summary["fraud_dollars_total"] = float(fraud.amount.clip(lower=0).sum())
        summary["fraud_dollars_stopped"] = float(fraud.amount[stopped].clip(lower=0).sum())

    s = summary
    print(f"\n===== FraudShield AI on the whole 2019 test year ({model}) =====")
    print(f"Transactions checked:        {s['transactions']:,}")
    print(f"  approved                   {s['approved']:,}")
    print(f"  asked to verify            {s['verified']:,}")
    print(f"  denied                     {s['denied']:,}")
    print(f"\nFraud cases:                 {s['fraud_cases']:,}")
    print(f"  stopped (verify or deny)   {s['fraud_stopped']:,}  ({s['fraud_stopped_pct']:.1%})")
    print(f"  denied outright            {s['fraud_denied_outright']:,}")
    if "fraud_dollars_total" in s:
        print(f"  fraud dollars stopped      ${s['fraud_dollars_stopped']:,.0f} of ${s['fraud_dollars_total']:,.0f}"
              f"  ({s['fraud_dollars_stopped'] / max(s['fraud_dollars_total'], 1):.1%})")
    print(f"\nReal customers:              {len(real):,}")
    print(f"  approved with no friction  {s['real_approved_pct']:.3%}")
    print(f"  asked to verify            {s['real_verified']:,}")
    print(f"  wrongly denied             {s['real_denied']:,}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"simulation_{model}.json", "w") as f:
        json.dump(summary, f, indent=2)

    if "date" in df.columns:
        monthly_chart(df, model)
    print(f"\nSaved {RESULTS_DIR / f'simulation_{model}.json'}")
    return summary


def monthly_chart(df, model):
    """Per month: fraud stopped vs missed, and real customers bothered."""
    month = df.date.dt.to_period("M")
    is_fraud = df.is_fraud == 1
    flagged = df.decision != "APPROVE"
    table = pd.DataFrame({
        "fraud stopped": (is_fraud & flagged).groupby(month).sum(),
        "fraud missed": (is_fraud & ~flagged).groupby(month).sum(),
        "real customers bothered": (~is_fraud & flagged).groupby(month).sum(),
    })
    print("\nPer month:")
    print(table.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    labels = table.index.strftime("%b")
    ax1.bar(labels, table["fraud stopped"], label="stopped", color="#2e7d32")
    ax1.bar(labels, table["fraud missed"], bottom=table["fraud stopped"], label="missed", color="#c62828")
    ax1.set(title="Fraud cases per month", ylabel="fraud cases")
    ax1.legend()
    ax2.bar(labels, table["real customers bothered"], color="#f9a825")
    ax2.set(title="Real customers asked to verify or denied", ylabel="customers")
    fig.suptitle(f"FraudShield AI on 2019 (unseen) - {model}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"simulation_{model}_monthly.png", dpi=120)
    plt.close(fig)
    print(f"Saved {RESULTS_DIR / f'simulation_{model}_monthly.png'}")


# ---------------------------------------------------------------------------
# Mode 3: one transaction
# ---------------------------------------------------------------------------
def lookup(df, model, verify_at, deny_at, txn_id):
    match = df[df["id"] == txn_id]
    if match.empty:
        raise SystemExit(f"Transaction {txn_id} is not in the 2019 test set")
    r = match.iloc[0]
    decision = decide([r.fraud_prob], verify_at, deny_at)[0]
    print(f"\nTransaction {txn_id}")
    for col in ["date", "amount", "merchant_state", "use_chip", "card_id", "merchant_id"]:
        if col in r.index:
            print(f"  {col:<16}{r[col]}")
    print(f"  {model} score   {r.fraud_prob:.4f}   (verify >= {verify_at:.4g}, deny >= {deny_at:.4g})")
    print(f"  decision        {decision}")
    print(f"  actually        {'FRAUD' if r.is_fraud else 'normal'}")


# ---------------------------------------------------------------------------
# Optional: prove the saved scores come from the real model
# ---------------------------------------------------------------------------
def check_live(rows):
    """Re-score the demo rows with models/lightgbm.joblib and compare to the saved scores."""
    import joblib
    from Prepare_data.prepare_data import load_split

    X_test, _, meta_test = load_split("test")
    model = joblib.load(MODEL_DIR / "lightgbm.joblib")
    lgb_saved = pd.read_parquet(PREDICTIONS_DIR / "lightgbm_test.parquet", columns=["id", "fraud_prob"])

    idx = meta_test.index[meta_test["id"].isin(rows["id"])]
    live = pd.Series(model.predict_proba(X_test.loc[idx])[:, 1], index=meta_test.loc[idx, "id"].to_numpy())
    saved = lgb_saved.set_index("id").fraud_prob.loc[live.index]
    print(f"\nLive check: re-scored {len(live)} transactions with models/lightgbm.joblib - "
          f"largest difference from saved scores: {np.abs(live - saved).max():.2e}")


def main():
    parser = argparse.ArgumentParser(description="FraudShield AI live demo")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--rows", type=int, default=25)
    parser.add_argument("--fraud", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--year", action="store_true", help="summarize the whole test year")
    parser.add_argument("--id", type=int, help="look up one transaction id")
    parser.add_argument("--check-live", action="store_true", help="re-score demo rows with the LightGBM model")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    verify_at, deny_at = load_thresholds(args.model)
    df = load_test(args.model)

    if args.id is not None:
        lookup(df, args.model, verify_at, deny_at, args.id)
    elif args.year:
        whole_year(df, args.model, verify_at, deny_at)
    else:
        rows = stream(df, args.model, verify_at, deny_at, args)
        if args.check_live:
            check_live(rows)


if __name__ == "__main__":
    main()
