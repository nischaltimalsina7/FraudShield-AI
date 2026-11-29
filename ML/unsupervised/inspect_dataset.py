import pyarrow.parquet as pq

# Open full dataset
file = pq.ParquetFile("data/transactions_clean.parquet")

# Inspect each row group's date range
for i in range(file.num_row_groups):
    df = file.read_row_group(
        i, columns=["date", "is_fraud"]
    ).to_pandas()

    print(f"\nRow group: {i + 1}")
    print("Transactions:", len(df))
    print("Start date:", df["date"].min())
    print("End date:", df["date"].max())
    print("Fraud distribution:")
    print(df["is_fraud"].value_counts(dropna=False))

    del df

    # Inspect the experimental sample dataset
sample = pq.read_table(
    "data/transactions_clean_sample.parquet",
    columns=["date", "is_fraud"]
).to_pandas()

print("\nSample Dataset:")
print("Start date:", sample["date"].min())
print("End date:", sample["date"].max())
print("Fraud distribution:")
print(sample["is_fraud"].value_counts())

# Load sample transaction IDs
sample_ids = pq.read_table(
    "data/transactions_clean_sample.parquet",
    columns=["id"]
).to_pandas()["id"]

# Check overlap with final testing groups
for i in [7, 8]:
    test = file.read_row_group(
        i, columns=["id", "is_fraud"]
    ).to_pandas()

    overlap = test["id"].isin(sample_ids)

    print(f"\nRow group: {i + 1}")
    print("Overlapping transactions:", overlap.sum())
    print("Overlapping fraud cases:",
          (overlap & (test["is_fraud"] == 1)).sum())
    print("Unseen fraud cases:",
          (~overlap & (test["is_fraud"] == 1)).sum())