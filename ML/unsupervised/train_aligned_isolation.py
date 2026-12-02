import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

# Define project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT_DIR / "data" / "transactions_clean.parquet"
MODEL_FILE = ROOT_DIR / "models" / "isolation_forest_aligned.joblib"

# Align with the supervised model's dataset periods
TRAIN_END = pd.Timestamp("2018-01-01")
VAL_END = pd.Timestamp("2019-01-01")

# Configure memory-efficient processing
BATCH_SIZE = 100000
TRAIN_SAMPLE_SIZE = 300000
RANDOM_STATE = 42

# Select anomaly detection features
features = [
    "amount",
    "hour",
    "day_of_week",
    "is_online",
    "has_error",
    "credit_limit",
    "credit_score",
    "amount_to_limit",
    "is_refund",
    "is_foreign",
    "card_expired"
]

# Open the dataset
file = pq.ParquetFile(DATA_FILE)

print("Total transactions:", file.metadata.num_rows)
print("Batch size:", BATCH_SIZE)
print("Training cutoff:", TRAIN_END)
print("Validation cutoff:", VAL_END)

# Initialize dataset counters
train_count = 0
val_count = 0
test_count = 0

train_fraud = 0
val_fraud = 0
test_fraud = 0

# Read and split transactions in smaller batches
for batch in file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date", "is_fraud"]
):
    df = batch.to_pandas()
    df["date"] = pd.to_datetime(df["date"])

    # Separate transactions by date
    train = df[df["date"] < TRAIN_END]

    val = df[
        (df["date"] >= TRAIN_END) &
        (df["date"] < VAL_END)
    ]

    test = df[df["date"] >= VAL_END]

    # Count transactions
    train_count += len(train)
    val_count += len(val)
    test_count += len(test)

    # Count fraudulent transactions
    train_fraud += train["is_fraud"].sum()
    val_fraud += val["is_fraud"].sum()
    test_fraud += test["is_fraud"].sum()

# Verify all transactions are included
assert train_count + val_count + test_count == file.metadata.num_rows

# Display chronological split results
print("\nDataset Split Summary:")

print("\nTraining transactions:", train_count)
print("Training fraud cases:", train_fraud)

print("\nValidation transactions:", val_count)
print("Validation fraud cases:", val_fraud)

print("\nTesting transactions:", test_count)
print("Testing fraud cases:", test_fraud)

print("\nTotal transactions:",
      train_count + val_count + test_count)

print("Total fraud cases:",
      train_fraud + val_fraud + test_fraud)

# Select random positions from the training dataset
rng = np.random.default_rng(RANDOM_STATE)

selected_rows = np.sort(
    rng.choice(
        train_count,
        size=TRAIN_SAMPLE_SIZE,
        replace=False
    )
)

training_samples = []
train_offset = 0

print("\nCollecting training samples...", flush=True)

# Read training features in smaller batches
for batch in file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date"] + features
):
    df = batch.to_pandas()
    df["date"] = pd.to_datetime(df["date"])

    # Include only transactions from the training period
    train = df[df["date"] < TRAIN_END]

    batch_end = train_offset + len(train)

    # Identify selected rows within the current batch
    positions = selected_rows[
        (selected_rows >= train_offset) &
        (selected_rows < batch_end)
    ] - train_offset

    if len(positions) > 0:
        training_samples.append(
            train.iloc[positions][features].copy()
        )

    train_offset = batch_end

# Combine selected training samples
X_train = pd.concat(
    training_samples,
    ignore_index=True
)

# Validate sample size and numerical values
assert len(X_train) == TRAIN_SAMPLE_SIZE
assert np.isfinite(X_train.to_numpy()).all()

print("\nTraining sample collected successfully!")
print("Training shape:", X_train.shape)
print("Missing values:", X_train.isna().sum().sum())

# Initialize the Isolation Forest model
model = IsolationForest(
    n_estimators=200,
    max_samples=2048,
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

# Train the model using selected transactions
print("\nTraining aligned Isolation Forest...", flush=True)

model.fit(X_train)

print("Model training completed successfully!")

# Release training data to reduce memory usage
del X_train, training_samples

# Store validation scores and labels
validation_scores = []
validation_labels = []

print("\nScoring validation transactions...", flush=True)

# Process validation data in smaller batches
for batch in file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date", "is_fraud"] + features
):
    df = batch.to_pandas()
    df["date"] = pd.to_datetime(df["date"])

    # Select transactions from 2018
    val = df[
        (df["date"] >= TRAIN_END) &
        (df["date"] < VAL_END)
    ]

    if val.empty:
        continue

    X_val = val[features]

    # Validate and calculate anomaly scores
    assert np.isfinite(X_val.to_numpy()).all()

    scores = -model.score_samples(X_val)

    validation_scores.append(scores)
    validation_labels.append(val["is_fraud"].to_numpy())

# Combine validation results
val_scores = np.concatenate(validation_scores)
y_val = np.concatenate(validation_labels)

assert len(y_val) == val_count

print("\nValidation scoring completed!")
print("Validation transactions:", len(y_val))
print("Fraud cases:", y_val.sum())

# Evaluate anomaly ranking performance
print("ROC-AUC:", round(
    roc_auc_score(y_val, val_scores), 4
))

print("Average Precision:", round(
    average_precision_score(y_val, val_scores), 4
))

# Calculate precision and recall at different thresholds
precision, recall, thresholds = precision_recall_curve(
    y_val, val_scores
)

# Compare thresholds at different recall targets
print("\nThreshold Comparison:")

for target in [0.30, 0.50, 0.70, 0.90]:

    valid = np.where(recall[:-1] >= target)[0]

    index = valid[np.argmax(precision[valid])]
    threshold = thresholds[index]

    predictions = (val_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    print(
        f"Target: {target:.0%} | "
        f"Threshold: {threshold:.4f} | "
        f"Recall: {recall[index]:.2%} | "
        f"Precision: {precision[index]:.2%} | "
        f"Detected: {tp} | "
        f"False alarms: {fp}"
    )

# Select threshold with at least 70% recall
valid = np.where(recall[:-1] >= 0.70)[0]

selected_index = valid[np.argmax(precision[valid])]
final_threshold = float(thresholds[selected_index])

print("\nSelected threshold:", final_threshold)
print("Selected recall:", round(recall[selected_index], 4))
print("Selected precision:", round(precision[selected_index], 4))

# Store testing scores and labels
test_scores = []
test_labels = []

print("\nScoring testing transactions...", flush=True)

# Process testing transactions in smaller batches
for batch in file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date", "is_fraud"] + features
):
    df = batch.to_pandas()
    df["date"] = pd.to_datetime(df["date"])

    # Select transactions from 2019 onward
    test = df[df["date"] >= VAL_END]

    if test.empty:
        continue

    X_test = test[features]

    # Validate and calculate anomaly scores
    assert np.isfinite(X_test.to_numpy()).all()

    scores = -model.score_samples(X_test)

    test_scores.append(scores)
    test_labels.append(test["is_fraud"].to_numpy())

# Combine testing results
test_scores = np.concatenate(test_scores)
y_test = np.concatenate(test_labels)

assert len(y_test) == test_count

# Apply the threshold selected during validation
y_pred = (test_scores >= final_threshold).astype(int)

# Display final testing results
print("\nFinal Testing Results:")
print("Total transactions:", len(y_test))
print("Fraud cases:", y_test.sum())
print("Selected threshold:", final_threshold)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Fraud"],
    zero_division=0
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, test_scores), 4
))

print("Average Precision:", round(
    average_precision_score(y_test, test_scores), 4
))

# Create the model storage directory
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

# Store the trained model and prediction configuration
model_bundle = {
    "model": model,
    "features": features,
    "threshold": final_threshold
}

# Save the aligned Isolation Forest model
joblib.dump(model_bundle, MODEL_FILE)

print("\nAligned Isolation Forest saved successfully!")
print("Model location:", MODEL_FILE)
