import json
import joblib
import requests
import pandas as pd
import pyarrow.parquet as pq

from pathlib import Path
from backend.schemas import HybridInput
from ML.evaluate_hybrid import predict_supervised


# Configure paths and API
ROOT = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000/predict-hybrid"
DATA_PATH = ROOT / "data" / "transactions_clean.parquet"

FEATURES = list(HybridInput.model_fields)
EXPECTED = {"APPROVE", "VERIFY", "DENY"}


# Send a historical transaction to the API
def analyze_transaction(row):

    transaction = HybridInput.model_validate(
        row[FEATURES].to_dict()
    ).model_dump(mode="json")

    response = requests.post(
        API_URL,
        json=transaction,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# Display transaction and model results
def display_result(row, result):

    actual = (
        "FRAUDULENT"
        if row["is_fraud"] == 1
        else "LEGITIMATE"
    )

    print("\n" + "=" * 50)
    print("Transaction ID:", row["id"])
    print("Date:", row["date"])
    print(f"Amount: ${row['amount']:.2f}")
    print("Card type:", row["card_type"])
    print("Actual:", actual)
    print("Decision:", result["decision"])
    print("Risk score:", round(result["risk_score"], 6))
    print("Suspicious votes:", result["suspicious_votes"], "/ 4")

    for model, vote in result["model_votes"].items():

        status = "FLAGGED" if vote else "NORMAL"

        print(f"{model}: {status}")


# Verify all three decisions
def main():

    print("FraudShield AI - Hybrid Integration Test")

    # Load existing decision configuration
    with open(
        ROOT / "results" / "hybrid_evaluation.json"
    ) as file:
        config = json.load(file)

    deny_threshold = config["deny_threshold"]

    if deny_threshold is None:
        raise RuntimeError("DENY decision is disabled")

    # Load LightGBM to identify DENY candidates
    lightgbm_bundle = joblib.load(
        ROOT / "models" / "lightgbm_payment.joblib"
    )

    parquet = pq.ParquetFile(DATA_PATH)

    observed = set()
    scanned = 0
    api_requests = 0

    print("DENY threshold:", deny_threshold)
    print("Searching historical test transactions...")

    # Process historical transactions in batches
    for batch in parquet.iter_batches(
        batch_size=25000,
        columns=FEATURES + ["id", "date", "is_fraud"]
    ):

        df = batch.to_pandas()

        df = df[
            pd.to_datetime(df["date"]) >= "2019-01-01"
        ].reset_index(drop=True)

        if df.empty:
            continue

        scanned += len(df)

        candidates = []

        # Select legitimate transactions
        if "APPROVE" not in observed:

            normal = df[df["is_fraud"] == 0]

            candidates.append(normal.head(5))

        # Select fraudulent transactions
        if "VERIFY" not in observed:

            fraud = df[df["is_fraud"] == 1]

            candidates.append(fraud.head(20))

        # Find transactions eligible for DENY
        if "DENY" not in observed:

            scores = predict_supervised(
                df,
                lightgbm_bundle
            )

            high_risk = df[scores >= deny_threshold]

            candidates.append(high_risk)

        if not candidates:
            continue

        transactions = pd.concat(
            candidates
        ).drop_duplicates(subset="id")

        # Verify decisions through the actual API
        for _, row in transactions.iterrows():

            result = analyze_transaction(row)

            api_requests += 1

            decision = result["decision"]

            if decision not in observed:

                observed.add(decision)

                display_result(row, result)

            if EXPECTED.issubset(observed):
                break

        if EXPECTED.issubset(observed):
            break

    # Display final integration test results
    print("\n" + "=" * 50)
    print("INTEGRATION TEST SUMMARY")
    print("=" * 50)

    print("Test transactions scanned:", scanned)
    print("API requests:", api_requests)
    print("Decisions observed:", sorted(observed))

    for decision in sorted(EXPECTED):

        status = "PASS" if decision in observed else "FAIL"

        print(f"{decision}: {status}")

    if not EXPECTED.issubset(observed):

        raise AssertionError(
            f"Missing decisions: {EXPECTED - observed}"
        )

    print("\nAll three transaction decisions verified!")


if __name__ == "__main__":
    main()