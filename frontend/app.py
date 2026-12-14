import streamlit as st
import requests
import json
import pandas as pd

from pathlib import Path


# Application configuration
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    ROOT / "results" / "unified_evaluation.json"
)

MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "lightgbm": "LightGBM",
    "isolation_forest": "Isolation Forest",
    "minibatch_kmeans": "MiniBatch K-Means",
    "transformer": "Transformer",
    "random_forest": "Random Forest"
}


# Load evaluation results
def load_evaluation():

    with open(RESULTS_PATH) as file:
        return json.load(file)


# Request a random historical transaction
def random_transaction(fraud):

    response = requests.get(
        f"{API_URL}/random-test-id",
        params={"fraud": fraud},
        timeout=60
    )

    response.raise_for_status()

    return int(response.json()["transaction_id"])


# Run unified fraud prediction
def analyze_transaction(transaction_id):

    response = requests.post(
        f"{API_URL}/predict-unified/{transaction_id}",
        timeout=60
    )

    response.raise_for_status()

    return response.json()


# Application heading
st.title("🛡️ FraudShield AI")

st.caption(
    "Intelligent Payment Card Fraud Detection "
    "and Transaction Decision System"
)


# Check backend connectivity
try:

    response = requests.get(
        f"{API_URL}/health",
        timeout=3
    )

    response.raise_for_status()

    st.markdown("🟢 System Online | Six-Model Unified System")

except requests.RequestException:

    st.error("Backend is offline. Start the FastAPI server.")
    st.stop()


# Load historical evaluation
try:

    evaluation = load_evaluation()

except (OSError, ValueError) as error:

    st.error(f"Evaluation unavailable: {error}")
    st.stop()


metrics = evaluation["test"]

total = (
    metrics["true_positive"]
    + metrics["true_negative"]
    + metrics["false_positive"]
    + metrics["false_negative"]
)

fraud_cases = (
    metrics["true_positive"]
    + metrics["false_negative"]
)


# Combined system performance
st.divider()

st.subheader("Combined Model Performance")

st.caption(
    f"Historical test dataset: {total:,} transactions | "
    f"{fraud_cases:,} actual fraud cases"
)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Accuracy",
    f"{metrics['accuracy']:.2%}"
)

col2.metric(
    "Precision",
    f"{metrics['precision']:.2%}"
)

col3.metric(
    "Recall",
    f"{metrics['recall']:.2%}"
)

col4.metric(
    "F1 Score",
    f"{metrics['f1_score']:.2%}"
)

col5.metric(
    "Denial Precision",
    f"{evaluation['test_decisions']['DENY']['fraud_rate']:.2%}"
)


# Individual model performance
st.subheader("Individual Model Performance")

rows = []

for key, name in MODEL_NAMES.items():

    model = evaluation["individual_test"][key]

    rows.append({
        "Model": name,
        "Accuracy": f"{model['accuracy']:.2%}",
        "Precision": f"{model['precision']:.2%}",
        "Recall": f"{model['recall']:.2%}",
        "F1 Score": f"{model['f1_score']:.2%}"
    })


# Add combined system results
rows.append({
    "Model": "FraudShield AI (Combined)",
    "Accuracy": f"{metrics['accuracy']:.2%}",
    "Precision": f"{metrics['precision']:.2%}",
    "Recall": f"{metrics['recall']:.2%}",
    "F1 Score": f"{metrics['f1_score']:.2%}"
})

st.dataframe(
    pd.DataFrame(rows),
    hide_index=True,
    use_container_width=True,
    height=285
)

st.caption(
    "Combined strategy: Equal Combined Scoring. "
    "VERIFY and DENY are counted as fraud alerts."
)


# Live transaction screening
st.divider()

st.subheader("Live Transaction Screening")

st.caption(
    "Replay a historical transaction through all six "
    "trained models to generate one final decision."
)


# Initialize session state
if "unified_lookup_id" not in st.session_state:
    st.session_state.unified_lookup_id = 22877572

if "unified_result" not in st.session_state:
    st.session_state.unified_result = None


# Random transaction selection
col1, col2 = st.columns(2)

if col1.button(
    "Random Legitimate Transaction",
    use_container_width=True
):

    try:

        st.session_state.unified_lookup_id = (
            random_transaction(False)
        )

        st.session_state.unified_result = None

    except requests.RequestException as error:

        st.error(str(error))


if col2.button(
    "Random Fraudulent Transaction",
    use_container_width=True
):

    try:

        st.session_state.unified_lookup_id = (
            random_transaction(True)
        )

        st.session_state.unified_result = None

    except requests.RequestException as error:

        st.error(str(error))


# Transaction ID input
transaction_id = st.number_input(
    "Transaction ID",
    min_value=1,
    step=1,
    key="unified_lookup_id"
)


# Analyze selected transaction
if st.button(
    "Analyze Transaction",
    type="primary",
    use_container_width=True
):

    st.session_state.unified_result = None

    try:

        with st.spinner("Running all six models..."):

            st.session_state.unified_result = (
                analyze_transaction(int(transaction_id))
            )

    except requests.RequestException as error:

        st.error(f"Prediction failed: {error}")


# Display latest prediction
result = st.session_state.unified_result

if (
    result is not None
    and result["transaction_id"] == int(transaction_id)
):

    transaction = result["transaction"]

    st.divider()

    left, right = st.columns(2)


    # Transaction details and final decision
    with left:

        st.subheader("Transaction Details")

        st.metric(
            "Transaction Amount",
            f"${transaction['amount']:,.2f}"
        )

        st.write(
            f"**Transaction ID:** {result['transaction_id']}"
        )

        st.write(
            f"**Date:** {transaction['date']}"
        )

        st.write(
            f"**Card:** {transaction['card_brand']} "
            f"{transaction['card_type']}"
        )

        st.write(
            f"**Payment Method:** {transaction['use_chip']}"
        )

        st.write(
            f"**Merchant Location:** "
            f"{transaction['merchant_state']}"
        )

        st.subheader("Final Combined Decision")

        decision = result["decision"]

        if decision == "APPROVE":

            st.success("APPROVE — Transaction approved")

        elif decision == "VERIFY":

            st.warning("VERIFY — Additional verification required")

        else:

            st.error("DENY — Transaction denied")

        st.metric(
            "Combined Risk Score",
            f"{result['risk_score'] * 100:.2f} / 100"
        )

        st.progress(
            min(max(float(result["risk_score"]), 0.0), 1.0)
        )

        st.caption(
            "Combined risk indicator, not fraud probability."
        )


    # Individual model predictions
    with right:

        st.subheader("Individual Model Predictions")

        prediction_rows = []

        for key, name in MODEL_NAMES.items():

            model = result["models"][key]

            prediction_rows.append({
                "Model": name,
                "Score": f"{model['score']:.4f}",
                "Threshold": f"{model['threshold']:.4f}",
                "Prediction": (
                    "🔴 SUSPICIOUS"
                    if model["is_suspicious"]
                    else "🟢 NORMAL"
                )
            })

        st.dataframe(
            pd.DataFrame(prediction_rows),
            hide_index=True,
            use_container_width=True,
            height=250
        )

        st.metric(
            "Suspicious Model Votes",
            f"{result['suspicious_votes']} / "
            f"{result['total_models']}"
        )

        st.caption(
            "Individual scores use model-specific scales."
        )

        st.subheader("Actual Transaction Label")

        actual_fraud = bool(transaction["is_fraud"])

        predicted_fraud = decision != "APPROVE"

        if actual_fraud:

            st.markdown(":red[**FRAUDULENT TRANSACTION**]")

        else:

            st.markdown(":green[**LEGITIMATE TRANSACTION**]")

        if predicted_fraud == actual_fraud:

            st.success("Correct fraud detection classification")

        else:

            st.warning("Incorrect fraud detection classification")


# Academic demonstration notice
st.divider()

st.caption(
    "FraudShield AI | Academic Machine Learning Project | "
    "Historical transaction simulation"
)