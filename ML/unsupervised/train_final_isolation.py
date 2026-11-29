import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import confusion_matrix, classification_report
import joblib
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

# Select training features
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

# Open full dataset
file = pq.ParquetFile("data/transactions_clean.parquet")

training_batches = []

# Sample transactions from the first six row groups
for i in range(6):
    batch = file.read_row_group(
        i, columns=features
    ).to_pandas()

    sample = batch.sample(
        n=50000,
        random_state=42 + i
    )

    training_batches.append(sample)
    print(f"Training group {i + 1} loaded")

    del batch

# Combine training samples
X_train = pd.concat(training_batches, ignore_index=True)

# Validate numerical values
assert np.isfinite(X_train.to_numpy()).all()

print("\nFinal training shape:", X_train.shape)

# Initialize the final Isolation Forest model
model = IsolationForest(
    n_estimators=200,
    max_samples=2048,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

# Train the model on representative transactions
print("\nTraining final Isolation Forest...", flush=True)

model.fit(X_train)

print("Final model training completed successfully!")

# Load validation data from row group 7
validation = file.read_row_group(
    6, columns=features + ["is_fraud"]
).to_pandas()

X_val = validation[features]
y_val = validation["is_fraud"]

# Validate numerical features
assert np.isfinite(X_val.to_numpy()).all()

print("\nValidation shape:", X_val.shape)
print("Fraud cases:", y_val.sum())

# Calculate validation anomaly scores
print("\nCalculating validation scores...", flush=True)

val_scores = -model.score_samples(X_val)

# Calculate precision and recall
precision, recall, thresholds = precision_recall_curve(
    y_val, val_scores
)

# Find the threshold with the highest F1-score
f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

# Display validation results
print("\nBest threshold:", round(best_threshold, 4))
print("Validation F1-score:", round(f1_scores[best_index], 4))
print("Validation precision:", round(precision[best_index], 4))
print("Validation recall:", round(recall[best_index], 4))

# Evaluate overall validation performance
print("\nValidation ROC-AUC:",
      round(roc_auc_score(y_val, val_scores), 4))

print("Validation Average Precision:",
      round(average_precision_score(y_val, val_scores), 4))

# Evaluate the selected threshold
y_val_pred = (val_scores >= best_threshold).astype(int)

print("\nValidation Confusion Matrix:")
print(confusion_matrix(y_val, y_val_pred))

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
        f"Threshold: {threshold:.4f} | "
        f"Recall: {recall[index]:.2%} | "
        f"Precision: {precision[index]:.2%} | "
        f"Detected: {tp} | "
        f"False alarms: {fp}"
    )
    # Select a high-recall anomaly threshold
valid = np.where(recall[:-1] >= 0.70)[0]

selected_index = valid[np.argmax(precision[valid])]
final_threshold = float(thresholds[selected_index])

print("\nSelected final threshold:", final_threshold)

test_scores = []
test_labels = []

# Evaluate the remaining two row groups
for i in [7, 8]:
    print(f"\nTesting row group {i + 1}...", flush=True)

    test = file.read_row_group(
        i, columns=features + ["is_fraud"]
    ).to_pandas()

    X_test = test[features]

    # Validate and score transactions
    assert np.isfinite(X_test.to_numpy()).all()

    scores = -model.score_samples(X_test)

    test_scores.append(scores)
    test_labels.append(test["is_fraud"].to_numpy())

    del X_test, test

# Combine test results
test_scores = np.concatenate(test_scores)
y_test = np.concatenate(test_labels)

y_pred = (test_scores >= final_threshold).astype(int)

# Display final evaluation metrics
print("\nFinal Testing Results:")
print("Total transactions:", len(y_test))
print("Fraud cases:", y_test.sum())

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
Path("models").mkdir(exist_ok=True)

# Store the model and prediction configuration
model_bundle = {
    "model": model,
    "features": features,
    "threshold": final_threshold
}

# Save the trained model
joblib.dump(
    model_bundle,
    "models/isolation_forest.joblib"
)

print("\nIsolation Forest model saved successfully!")