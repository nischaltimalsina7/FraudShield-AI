import requests
import pandas as pd
import pyarrow.parquet as pq

from backend.schemas import HybridInput


# Configure API and dataset
API_URL = "http://127.0.0.1:8000/predict-hybrid"
DATA_PATH = "data/transactions_clean.parquet"

FEATURES = list(HybridInput.model_fields)


# Load historical test transactions
parquet = pq.ParquetFile(DATA_PATH)

samples = []

for batch in parquet.iter_batches(
    batch_size=25000,
    columns=FEATURES + ["date", "is_fraud"]
):

    df = batch.to_pandas()

    df = df[
        pd.to_datetime(df["date"]) >= "2019-01-01"
    ]

    if not df.empty:
        samples.append(df)

    if sum(len(s) for s in samples) >= 100000:
        break


# Select legitimate and fraudulent transactions
data = pd.concat(samples, ignore_index=True)

normal = data[data["is_fraud"] == 0].sample(
    n=5, random_state=42
)

fraud = data[data["is_fraud"] == 1]

fraud = fraud.sample(
    n=min(30, len(fraud)),
    random_state=42
)

transactions = pd.concat([normal, fraud])

decisions = set()


# Send transactions to the hybrid API
for _, row in transactions.iterrows():

    transaction = HybridInput.model_validate(
        row[FEATURES].to_dict()
    ).model_dump(mode="json")

    response = requests.post(
        API_URL,
        json=transaction,
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    actual = (
        "FRAUDULENT"
        if row["is_fraud"] == 1
        else "LEGITIMATE"
    )

    decisions.add(result["decision"])

    print("\n" + "-" * 45)
    print(f"Amount: ${row['amount']:.2f}")
    print("Card type:", row["card_type"])
    print("Actual:", actual)
    print("Decision:", result["decision"])
    print("Risk score:", round(result["risk_score"], 6))
    print("Suspicious votes:", result["suspicious_votes"], "/ 4")

    for model, vote in result["model_votes"].items():
        print(f"{model}: {'FLAGGED' if vote else 'NORMAL'}")


print("\nDecisions observed:", sorted(decisions))