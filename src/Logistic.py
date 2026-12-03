import pandas as pd

p = pd.read_parquet("predictions/lightgbm_val.parquet")
total_fraud = p["is_fraud"].sum()

print(f"{'verify_at':>9} {'deny_at':>8} | {'fraud stopped':>13} | {'real asked to verify':>20} | {'real denied':>11} | {'deny = fraud':>12}")
for verify_at, deny_at in [(0.01, 0.5), (0.02, 0.5), (0.05, 0.5), (0.05, 0.8), (0.1, 0.8), (0.2, 0.9)]:
    verify = p[(p.fraud_prob >= verify_at) & (p.fraud_prob < deny_at)]
    deny = p[p.fraud_prob >= deny_at]
    stopped = verify.is_fraud.sum() + deny.is_fraud.sum()
    deny_precision = deny.is_fraud.mean() if len(deny) else 0
    print(f"{verify_at:>9} {deny_at:>8} | {stopped / total_fraud:>12.1%} | {(verify.is_fraud == 0).sum():>20,} | "
          f"{(deny.is_fraud == 0).sum():>11,} | {deny_precision:>11.1%}")
