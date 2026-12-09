from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import precision_recall_curve
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

print("Script started", flush=True)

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

# Load and sort transactions
df = pd.read_parquet(
    "data/transactions_clean_sample.parquet",
    columns=features + ["date", "is_fraud"]
)

df = df.sort_values("date")

# Check numerical values
assert np.isfinite(df[features].to_numpy()).all()

# Split data chronologically into training, validation and testing
train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

X_train = df.iloc[:train_end][features]
X_val = df.iloc[train_end:val_end][features]
X_test = df.iloc[val_end:][features]

# Extract fraud labels for evaluation
y_val = df.iloc[train_end:val_end]["is_fraud"]
y_test = df.iloc[val_end:]["is_fraud"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

# Initialize Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

# Train the model
print("Training Isolation Forest...", flush=True)
model.fit(X_train)

print("Model training completed successfully!")

# Calculate validation anomaly scores
val_scores = -model.score_samples(X_val)

# Calculate precision and recall for different thresholds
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

print("\nBest threshold:", round(best_threshold, 4))
print("Validation F1-score:", round(f1_scores[best_index], 4))

# Predict using the optimized threshold
anomaly_scores = -model.score_samples(X_test)
y_pred = (anomaly_scores >= best_threshold).astype(int)

# Evaluate model performance
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Fraud"],
    zero_division=0
))

print("ROC-AUC:", round(roc_auc_score(y_test, anomaly_scores), 4))
print("Average Precision:", round(average_precision_score(
    y_test, anomaly_scores
), 4))