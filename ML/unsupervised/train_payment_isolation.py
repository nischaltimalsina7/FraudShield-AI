from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

# Configure dataset and model paths
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "transactions_clean.parquet"
MODEL_PATH = ROOT_DIR / "models" / "isolation_forest_payment.joblib"

# Configure chronological dataset splits
TRAIN_END = pd.Timestamp("2018-01-01")
VAL_END = pd.Timestamp("2019-01-01")

# Configure training parameters
BATCH_SIZE = 100000
TRAIN_SAMPLE_SIZE = 300000
RANDOM_STATE = 42

# Numerical transaction features
NUMERICAL_FEATURES = [
    "amount",
    "hour",
    "day_of_week",
    "is_foreign",
    "is_refund",
    "card_expired"
]

# Categorical transaction features
CATEGORICAL_FEATURES = [
    "card_type",
    "mcc",
    "use_chip"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
# Open dataset for batch processing
parquet_file = pq.ParquetFile(DATA_PATH)

total_rows = 0
missing_values = pd.Series(0, index=FEATURES)

card_types = set()
transaction_methods = set()
merchant_categories = set()



invalid_numeric_rows = 0

print("Validating payment transaction dataset...")

# Inspect each batch without loading the full dataset
for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=FEATURES
):
    df = batch.to_pandas()

    total_rows += len(df)
    missing_values += df.isnull().sum()

    # Collect unique categorical values
    card_types.update(df["card_type"].dropna().unique())
    transaction_methods.update(df["use_chip"].dropna().unique())
    merchant_categories.update(df["mcc"].dropna().unique())

    
    invalid_numeric_rows += (
        ~np.isfinite(df[NUMERICAL_FEATURES].to_numpy())
    ).any(axis=1).sum()

# Display dataset validation results
print("\nTotal transactions:", total_rows)

print("\nMissing values:")
print(missing_values)

print("\nCard types:", sorted(card_types))
print("Transaction methods:", sorted(transaction_methods))
print("Unique merchant categories:", len(merchant_categories))


print("Invalid numerical rows:", invalid_numeric_rows)

print("\nDataset validation completed.")

# Count transactions in each chronological split
train_count = 0
val_count = 0
test_count = 0

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date"]
):
    dates = batch.to_pandas()["date"]

    train_count += (dates < TRAIN_END).sum()

    val_count += (
        (dates >= TRAIN_END) & (dates < VAL_END)
    ).sum()

    test_count += (dates >= VAL_END).sum()

print("\nDataset splits:")
print("Training:", train_count)
print("Validation:", val_count)
print("Testing:", test_count)

# Select random positions from the training period
rng = np.random.default_rng(RANDOM_STATE)

sample_positions = np.sort(
    rng.choice(
        train_count,
        size=TRAIN_SAMPLE_SIZE,
        replace=False
    )
)

training_parts = []
offset = 0

# Collect selected training transactions in batches
for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date"] + FEATURES
):
    df = batch.to_pandas()

    train_df = df.loc[df["date"] < TRAIN_END, FEATURES]

    batch_end = offset + len(train_df)

    selected = sample_positions[
        (sample_positions >= offset) &
        (sample_positions < batch_end)
    ] - offset

    if len(selected) > 0:
        training_parts.append(train_df.iloc[selected])

    offset = batch_end

# Combine sampled training transactions
X_train = pd.concat(training_parts, ignore_index=True)

print("\nTraining sample shape:", X_train.shape)
print("Missing values:", X_train.isnull().sum().sum())

print("\nTraining card distribution:")
print(X_train["card_type"].value_counts())

print("\nTraining sample collection completed.")

# Verify training sample
assert X_train.shape == (TRAIN_SAMPLE_SIZE, len(FEATURES))
assert X_train.isnull().sum().sum() == 0
assert "account_age_years" not in FEATURES

# Encode categorical transaction features
preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", "passthrough", NUMERICAL_FEATURES),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        )
    ]
)

# Configure Isolation Forest
isolation_model = IsolationForest(
    n_estimators=200,
    max_samples=2048,
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

# Combine preprocessing and model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("isolation_forest", isolation_model)
])

# Train the independent payment card model
print("\nTraining Payment Card Isolation Forest...")

model.fit(X_train)

print("Model training completed successfully!")

# Collect validation scores and fraud labels
validation_scores = []
validation_labels = []

print("\nEvaluating validation dataset...")

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date", "is_fraud"] + FEATURES
):
    df = batch.to_pandas()

    val_df = df[
        (df["date"] >= TRAIN_END) &
        (df["date"] < VAL_END)
    ]

    if val_df.empty:
        continue

    scores = -model.score_samples(val_df[FEATURES])

    validation_scores.append(scores)
    validation_labels.append(val_df["is_fraud"].to_numpy())

# Combine validation results
y_val = np.concatenate(validation_labels)
val_scores = np.concatenate(validation_scores)

print("Validation transactions:", len(y_val))
print("Validation fraud cases:", y_val.sum())

# Evaluate anomaly detection performance
print("Validation ROC-AUC:", round(
    roc_auc_score(y_val, val_scores), 4
))

print("Average Precision:", round(
    average_precision_score(y_val, val_scores), 4
))

# Calculate precision and recall across thresholds
precision, recall, thresholds = precision_recall_curve(
    y_val, val_scores
)

# Compare thresholds at different recall targets
print("\nThreshold Comparison:")

for target in [0.30, 0.50, 0.70, 0.90]:

    eligible = np.where(recall[:-1] >= target)[0]

    if len(eligible) == 0:
        continue

    best = eligible[np.argmax(precision[eligible])]

    predictions = val_scores >= thresholds[best]

    detected = np.sum(predictions & (y_val == 1))
    false_alarms = np.sum(predictions & (y_val == 0))

    print(
        f"Target: {target:.0%} | "
        f"Threshold: {thresholds[best]:.4f} | "
        f"Recall: {recall[best]:.2%} | "
        f"Precision: {precision[best]:.2%} | "
        f"Detected: {detected} | "
        f"False alarms: {false_alarms}"
    )

# Select highest precision with at least 70% recall
eligible = np.where(recall[:-1] >= 0.70)[0]

best = eligible[np.argmax(precision[eligible])]

final_threshold = float(thresholds[best])

print("\nSelected threshold:", final_threshold)
print("Selected recall:", round(recall[best], 4))
print("Selected precision:", round(precision[best], 4))

# Collect testing scores and fraud labels
test_scores = []
test_labels = []

print("\nEvaluating final testing dataset...")

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["date", "is_fraud"] + FEATURES
):
    df = batch.to_pandas()

    test_df = df[df["date"] >= VAL_END]

    if test_df.empty:
        continue

    scores = -model.score_samples(test_df[FEATURES])

    test_scores.append(scores)
    test_labels.append(test_df["is_fraud"].to_numpy())

# Combine testing results
y_test = np.concatenate(test_labels)
scores_test = np.concatenate(test_scores)

# Apply the threshold selected during validation
y_pred = (scores_test >= final_threshold).astype(int)

# Display final model performance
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
    digits=4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, scores_test), 4
))

print("Average Precision:", round(
    average_precision_score(y_test, scores_test), 4
))

# Save trained model and preprocessing pipeline
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump({
    "model": model,
    "features": FEATURES,
    "threshold": final_threshold
}, MODEL_PATH)

print("\nModel saved successfully:", MODEL_PATH)
