import streamlit as st
import requests
import json
import pandas as pd
import pyarrow.parquet as pq

from pathlib import Path


# Application configuration
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Data" / "transactions_clean.parquet"
RESULTS_PATH = ROOT / "results" / "hybrid_evaluation.json"


# Required hybrid model features
FEATURES = [
    "amount",
    "hour",
    "day_of_week",
    "month",
    "is_foreign",
    "is_refund",
    "card_expired",
    "has_chip",
    "card_type",
    "card_brand",
    "mcc",
    "use_chip",
    "merchant_state",
    "current_age",
    "yearly_income",
    "total_debt",
    "credit_score",
    "num_credit_cards"
]


MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "lightgbm": "LightGBM",
    "isolation_forest": "Isolation Forest",
    "minibatch_kmeans": "MiniBatch K-Means"
}


MERCHANTS = {
    "Grocery Store": 5411,
    "Restaurant": 5812,
    "Gas Station": 5541,
    "Department Store": 5311,
    "Jewelry Store": 5944,
    "Electronics Store": 5732,
    "Clothing Store": 5651,
    "Hotel": 7011,
    "Airline": 4511,
    "Pharmacy": 5912
}


DAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]


METRIC_COLUMNS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]


# Initialize session state
defaults = {
    "screening_running": False,
    "screening_history": [],
    "screening_index": 0,
    "screening_error": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# Load historical demonstration transactions
@st.cache_data(show_spinner=False)
def load_transactions():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Historical transaction dataset is unavailable."
        )

    parquet = pq.ParquetFile(DATA_PATH)

    normal_samples = []
    fraud_samples = []

    normal_count = 0

    for batch in parquet.iter_batches(
        batch_size=25000,
        columns=FEATURES + ["id", "date", "is_fraud"]
    ):

        df = batch.to_pandas()

        df = df[
            pd.to_datetime(df["date"]) >= "2019-01-01"
        ]

        if df.empty:
            continue

        normal = df[df["is_fraud"] == 0]
        fraud = df[df["is_fraud"] == 1]

        # Collect legitimate transactions
        if normal_count < 80:

            remaining = 80 - normal_count

            selected = normal.head(remaining)

            normal_samples.append(selected)

            normal_count += len(selected)

        # Collect fraudulent transactions
        if not fraud.empty:

            fraud_samples.append(fraud)

    if not normal_samples or not fraud_samples:

        raise RuntimeError(
            "Insufficient historical transactions."
        )

    normal_data = pd.concat(
        normal_samples,
        ignore_index=True
    )

    fraud_data = pd.concat(
        fraud_samples,
        ignore_index=True
    )

    # Create a fraud-enriched demonstration sample
    fraud_data = fraud_data.sample(
        n=min(20, len(fraud_data))
    )

    transactions = pd.concat(
        [normal_data, fraud_data],
        ignore_index=True
    )

    return transactions.sample(
        frac=1
    ).reset_index(drop=True)


# Convert transaction features into JSON-compatible values
def prepare_transaction(row):

    return {
        "amount": float(row["amount"]),
        "hour": int(row["hour"]),
        "day_of_week": int(row["day_of_week"]),
        "month": int(row["month"]),
        "is_foreign": int(row["is_foreign"]),
        "is_refund": int(row["is_refund"]),
        "card_expired": int(row["card_expired"]),
        "has_chip": int(row["has_chip"]),
        "card_type": str(row["card_type"]),
        "card_brand": str(row["card_brand"]),
        "mcc": int(row["mcc"]),
        "use_chip": str(row["use_chip"]),
        "merchant_state": str(row["merchant_state"]),
        "current_age": float(row["current_age"]),
        "yearly_income": float(row["yearly_income"]),
        "total_debt": float(row["total_debt"]),
        "credit_score": float(row["credit_score"]),
        "num_credit_cards": int(row["num_credit_cards"])
    }


# Send transaction to the hybrid backend
def analyze_transaction(transaction):

    response = requests.post(
        f"{API_URL}/predict-hybrid",
        json=transaction,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# Display the final transaction decision
def show_decision(result):

    decision = result["decision"]

    if decision == "APPROVE":

        st.success("APPROVE — Transaction approved")

    elif decision == "VERIFY":

        st.warning("VERIFY — Additional verification required")

    else:

        st.error("DENY — Transaction denied")

    st.caption(result["reason"])

    col1, col2 = st.columns(2)

    col1.metric(
        "LightGBM Risk Score",
        f"{result['risk_score']:.4f}"
    )

    col2.metric(
        "Suspicious Model Votes",
        f"{result['suspicious_votes']} / {result['total_models']}"
    )


# Display individual model predictions
def show_model_predictions(result):

    st.markdown("**Individual Model Predictions**")

    for model, name in MODEL_NAMES.items():

        flagged = result["model_votes"][model]

        col1, col2 = st.columns([3, 1])

        col1.write(name)

        if flagged:

            col2.markdown(":red[FLAGGED]")

        else:

            col2.markdown(":green[NORMAL]")


# Calculate classification metrics
def calculate_metrics(actual, predicted):

    if len(actual) != len(predicted):
        raise ValueError("Prediction and label lengths differ.")

    tp = sum(
        a and p for a, p in zip(actual, predicted)
    )

    tn = sum(
        not a and not p for a, p in zip(actual, predicted)
    )

    fp = sum(
        not a and p for a, p in zip(actual, predicted)
    )

    fn = sum(
        a and not p for a, p in zip(actual, predicted)
    )

    def divide(a, b):

        return a / b if b else None

    return {
        "Accuracy": divide(
            tp + tn,
            tp + tn + fp + fn
        ),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "F1 Score": divide(
            2 * tp,
            2 * tp + fp + fn
        ),
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
        "True Negatives": tn
    }


# Load historical model evaluation results
def load_performance():

    if not RESULTS_PATH.exists():

        raise FileNotFoundError(
            "Hybrid evaluation results are unavailable."
        )

    with open(RESULTS_PATH, "r") as file:

        evaluation = json.load(file)

    results = evaluation["test"]

    model_keys = {
        "Logistic Regression": "logistic_only",
        "LightGBM": "lightgbm_only",
        "Isolation Forest": "isolation_only",
        "MiniBatch K-Means": "kmeans_only",
        "Hybrid System": evaluation["selected_strategy"]
    }

    rows = []

    for name, key in model_keys.items():

        metrics = results[key]

        rows.append({
            "Model": name,
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1 Score": metrics["f1_score"],
            "True Positives": metrics["true_positive"],
            "False Positives": metrics["false_positive"],
            "False Negatives": metrics["false_negative"],
            "True Negatives": metrics["true_negative"]
        })

    return pd.DataFrame(rows), evaluation


# Format and display performance metrics
def show_performance_table(df):

    display = df[
        ["Model"] + METRIC_COLUMNS
    ].copy()

    for col in METRIC_COLUMNS:

        display[col] = display[col].apply(
            lambda value: (
                f"{value * 100:.2f}%"
                if pd.notna(value)
                else "N/A"
            )
        )

    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True
    )


# Display historical model performance
def show_historical_performance():

    st.subheader("Historical Model Performance")

    try:

        df, evaluation = load_performance()

    except (OSError, KeyError, ValueError) as error:

        st.error(
            f"Evaluation results unavailable: {error}"
        )

        return

    hybrid = df[
        df["Model"] == "Hybrid System"
    ].iloc[0]

    total = int(
        hybrid["True Positives"]
        + hybrid["True Negatives"]
        + hybrid["False Positives"]
        + hybrid["False Negatives"]
    )

    fraud_cases = int(
        hybrid["True Positives"]
        + hybrid["False Negatives"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical Test Transactions",
        f"{total:,}"
    )

    col2.metric(
        "Actual Fraud Cases",
        f"{fraud_cases:,}"
    )

    col3.metric(
        "Hybrid Fraud Detected",
        f"{int(hybrid['True Positives']):,}"
    )

    st.caption(
        "Historical test period: January–October 2019. "
        "Metrics use the saved evaluation results."
    )

    st.markdown("**Hybrid System Performance**")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{hybrid['Accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{hybrid['Precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{hybrid['Recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{hybrid['F1 Score'] * 100:.2f}%"
    )

    st.markdown("**Individual Model Comparison**")

    show_performance_table(df)

    metric = st.selectbox(
        "Select Performance Metric",
        ["F1 Score", "Precision", "Recall", "Accuracy"],
        key="historical_metric"
    )

    chart = df.set_index("Model")[[metric]] * 100

    st.bar_chart(chart)

    st.caption(
        "Chart values are percentages. Accuracy alone "
        "does not measure fraud detection effectiveness."
    )

    with st.expander("Detailed Detection Results"):

        st.dataframe(
            df[
                [
                    "Model",
                    "True Positives",
                    "False Positives",
                    "False Negatives",
                    "True Negatives"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

        st.write(
            "**True Positive:** Fraud correctly flagged."
        )

        st.write(
            "**False Positive:** Legitimate transaction flagged."
        )

        st.write(
            "**False Negative:** Fraud missed by the model."
        )

        st.write(
            "**True Negative:** Legitimate transaction correctly classified."
        )

    with st.expander("Hybrid Decision Strategy"):

        st.write(
            "**Strategy:** Majority voting"
        )

        st.write(
            "At least three of the four models must flag "
            "a transaction before it is considered suspicious."
        )

        deny_threshold = evaluation["deny_threshold"]

        if deny_threshold is not None:

            st.write(
                f"**LightGBM denial threshold:** "
                f"{deny_threshold:.6f}"
            )

        else:

            st.write("Automatic denial is disabled.")

        st.write(
            "**APPROVE:** Fewer than three suspicious votes."
        )

        st.write(
            "**VERIFY:** Majority agreement without "
            "sufficient risk for automatic denial."
        )

        st.write(
            "**DENY:** Majority agreement and risk score "
            "at or above the configured denial threshold."
        )


# Display live simulation performance
def show_live_performance(history):

    st.subheader("Live Model Performance")

    if not history:

        st.info(
            "Start the simulation to calculate live metrics."
        )

        return

    actual = [
        item["Actual"] == "Fraudulent"
        for item in history
    ]

    rows = []

    for key, name in MODEL_NAMES.items():

        predicted = [
            bool(item["Result"]["model_votes"][key])
            for item in history
        ]

        rows.append({
            "Model": name,
            **calculate_metrics(actual, predicted)
        })

    # Evaluate final hybrid decisions
    predicted = [
        item["Decision"] != "APPROVE"
        for item in history
    ]

    rows.append({
        "Model": "Hybrid System",
        **calculate_metrics(actual, predicted)
    })

    df = pd.DataFrame(rows)

    col1, col2 = st.columns(2)

    col1.metric(
        "Evaluated Transactions",
        len(history)
    )

    col2.metric(
        "Actual Fraud Cases",
        sum(actual)
    )

    show_performance_table(df)

    chart = df.set_index("Model")[
        ["Precision", "Recall", "F1 Score"]
    ] * 100

    st.bar_chart(chart)

    st.caption(
        "Live metrics update after every processed transaction. "
        "This demonstration uses a fraud-enriched sample and "
        "is not representative of real-world fraud frequency. "
        "N/A indicates an undefined metric."
    )


# Display financial impact of processed transactions
def show_financial_performance(history):

    st.subheader("Live Financial Analysis")

    if not history:

        st.info(
            "Financial metrics will appear after screening starts."
        )

        return

    total_fraud = sum(
        max(item["Amount"], 0)
        for item in history
        if item["Actual"] == "Fraudulent"
    )

    fraud_verified = sum(
        max(item["Amount"], 0)
        for item in history
        if item["Actual"] == "Fraudulent"
        and item["Decision"] == "VERIFY"
    )

    fraud_denied = sum(
        max(item["Amount"], 0)
        for item in history
        if item["Actual"] == "Fraudulent"
        and item["Decision"] == "DENY"
    )

    fraud_missed = sum(
        max(item["Amount"], 0)
        for item in history
        if item["Actual"] == "Fraudulent"
        and item["Decision"] == "APPROVE"
    )

    legitimate_flagged = sum(
        max(item["Amount"], 0)
        for item in history
        if item["Actual"] == "Legitimate"
        and item["Decision"] != "APPROVE"
    )

    legitimate_denied = sum(
        max(item["Amount"], 0)
        for item in history
        if item["Actual"] == "Legitimate"
        and item["Decision"] == "DENY"
    )

    fraud_flagged = fraud_verified + fraud_denied

    flagged_percentage = (
        fraud_flagged / total_fraud * 100
        if total_fraud > 0
        else None
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Fraud Amount",
        f"${total_fraud:,.2f}"
    )

    col2.metric(
        "Fraud Amount Flagged",
        f"${fraud_flagged:,.2f}"
    )

    col3.metric(
        "Fraud Amount Missed",
        f"${fraud_missed:,.2f}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fraud Amount Verified",
        f"${fraud_verified:,.2f}"
    )

    col2.metric(
        "Fraud Amount Denied",
        f"${fraud_denied:,.2f}"
    )

    col3.metric(
        "Fraud Amount Flagged %",
        (
            f"{flagged_percentage:.2f}%"
            if flagged_percentage is not None
            else "N/A"
        )
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Legitimate Amount Flagged",
        f"${legitimate_flagged:,.2f}"
    )

    col2.metric(
        "Legitimate Amount Denied",
        f"${legitimate_denied:,.2f}"
    )

    financial_chart = pd.DataFrame({
        "Decision": [
            "Verified",
            "Denied",
            "Missed"
        ],
        "Fraud Amount ($)": [
            fraud_verified,
            fraud_denied,
            fraud_missed
        ]
    })

    st.bar_chart(
        financial_chart.set_index("Decision")
    )

    st.caption(
        "Financial metrics represent positive payment amounts "
        "in the processed demonstration sample. Refunds are "
        "excluded. Flagged amounts represent potential fraud "
        "intervention, not confirmed financial savings."
    )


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

    st.markdown("🟢 System Online")

except requests.RequestException:

    st.error(
        "Backend is offline. Start the FastAPI server."
    )

    st.stop()


# Application navigation
simulation_tab, performance_tab, manual_tab = st.tabs([
    "Live Transaction Simulation",
    "Historical Model Performance",
    "Manual Transaction Screening"
])


# Historical performance dashboard
with performance_tab:

    show_historical_performance()


# Automated transaction screening
with simulation_tab:

    st.subheader("Automated Transaction Screening")

    st.caption(
        "Replay historical transactions through four machine "
        "learning models and the hybrid decision system."
    )

    st.caption(
        "The demonstration intentionally includes more "
        "fraud cases than real transaction traffic."
    )

    transactions = None

    try:

        with st.spinner("Loading historical transactions..."):

            transactions = load_transactions()

    except Exception as error:

        st.error(str(error))

    if transactions is not None:

        start_col, stop_col, reset_col = st.columns(3)

        if start_col.button(
            "▶ Start",
            use_container_width=True,
            disabled=(
                st.session_state.screening_running
                or st.session_state.screening_index
                >= len(transactions)
            )
        ):

            st.session_state.screening_running = True
            st.session_state.screening_error = None

            st.rerun()

        if stop_col.button(
            "■ Stop",
            use_container_width=True,
            disabled=not st.session_state.screening_running
        ):

            st.session_state.screening_running = False

            st.rerun()

        if reset_col.button(
            "↻ Reset",
            use_container_width=True
        ):

            st.session_state.screening_running = False
            st.session_state.screening_history = []
            st.session_state.screening_index = 0
            st.session_state.screening_error = None

            load_transactions.clear()

            st.rerun()


        # Refresh simulation every two seconds
        @st.fragment(
            run_every=(
                2
                if st.session_state.screening_running
                else None
            )
        )
        def automated_screening():

            history = st.session_state.screening_history

            # Process the next transaction
            if st.session_state.screening_running:

                index = st.session_state.screening_index

                if index < len(transactions):

                    row = transactions.iloc[index]

                    try:

                        transaction = prepare_transaction(row)

                        result = analyze_transaction(
                            transaction
                        )

                        actual = (
                            "Fraudulent"
                            if int(row["is_fraud"]) == 1
                            else "Legitimate"
                        )

                        history.append({
                            "ID": str(row["id"]),
                            "Amount": float(row["amount"]),
                            "Card": str(row["card_type"]),
                            "Method": str(row["use_chip"]),
                            "Merchant": int(row["mcc"]),
                            "Decision": result["decision"],
                            "Actual": actual,
                            "Result": result
                        })

                        st.session_state.screening_index += 1

                    except Exception as error:

                        st.session_state.screening_error = str(
                            error
                        )

                        st.session_state.screening_running = False

                        st.rerun()

                if (
                    st.session_state.screening_index
                    >= len(transactions)
                ):

                    st.session_state.screening_running = False

                    st.rerun()

            # Calculate transaction counters
            approved = sum(
                item["Decision"] == "APPROVE"
                for item in history
            )

            verified = sum(
                item["Decision"] == "VERIFY"
                for item in history
            )

            denied = sum(
                item["Decision"] == "DENY"
                for item in history
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Processed", len(history))
            col2.metric("Approved", approved)
            col3.metric("Verify", verified)
            col4.metric("Denied", denied)

            st.progress(
                min(len(history) / len(transactions), 1.0)
            )

            st.caption(
                f"{len(history)} of {len(transactions)} "
                "transactions processed"
            )

            if st.session_state.screening_running:

                st.caption("🟢 Simulation running")

            elif len(history) >= len(transactions):

                st.success("Automated screening completed.")

            elif history:

                st.caption("Simulation paused")

            if st.session_state.screening_error:

                st.error(
                    st.session_state.screening_error
                )

            if not history:

                st.info(
                    "Click Start to begin automated fraud screening."
                )

                return

            # Display the latest transaction
            current = history[-1]

            st.divider()

            left, right = st.columns(2)

            with left:

                st.subheader("Current Transaction")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Transaction Amount",
                    f"${current['Amount']:,.2f}"
                )

                col2.metric(
                    "Card Type",
                    current["Card"]
                )

                st.write(
                    f"**Transaction ID:** {current['ID']}"
                )

                st.write(
                    f"**Payment Method:** {current['Method']}"
                )

                st.write(
                    f"**Merchant Category:** {current['Merchant']}"
                )

                show_decision(current["Result"])

            with right:

                st.subheader("Model Predictions")

                show_model_predictions(
                    current["Result"]
                )

                st.divider()

                st.markdown("**Actual Historical Label**")

                if current["Actual"] == "Fraudulent":

                    st.markdown(
                        ":red[FRAUDULENT TRANSACTION]"
                    )

                else:

                    st.markdown(
                        ":green[LEGITIMATE TRANSACTION]"
                    )

                predicted_fraud = (
                    current["Decision"] != "APPROVE"
                )

                actual_fraud = (
                    current["Actual"] == "Fraudulent"
                )

                if predicted_fraud == actual_fraud:

                    st.success(
                        "Detection matches historical label."
                    )

                else:

                    st.warning(
                        "Detection differs from historical label."
                    )

            # Display live model performance
            st.divider()

            show_live_performance(history)

            # Display financial performance
            st.divider()

            show_financial_performance(history)

            # Display recent transaction history
            st.divider()

            st.subheader("Recent Transactions")

            recent = pd.DataFrame(
                history[-10:][::-1]
            )

            recent = recent[
                [
                    "ID",
                    "Amount",
                    "Card",
                    "Decision",
                    "Actual"
                ]
            ].copy()

            recent["Amount"] = recent["Amount"].apply(
                lambda amount: f"${amount:,.2f}"
            )

            st.dataframe(
                recent,
                hide_index=True,
                use_container_width=True
            )


        automated_screening()


# Manual anomaly screening
with manual_tab:

    st.subheader("Manual Transaction Screening")

    st.caption(
        "Manual screening uses the two unsupervised models "
        "because full customer information is not provided."
    )

    with st.form("manual_transaction"):

        col1, col2 = st.columns(2)

        with col1:

            amount = st.number_input(
                "Transaction Amount ($)",
                value=100.0,
                step=1.0
            )

            card_type = st.selectbox(
                "Card Type",
                [
                    "Credit",
                    "Debit",
                    "Debit (Prepaid)"
                ]
            )

            method = st.selectbox(
                "Payment Method",
                [
                    "Chip Transaction",
                    "Online Transaction",
                    "Swipe Transaction"
                ]
            )

            merchant = st.selectbox(
                "Merchant Category",
                list(MERCHANTS.keys())
            )

        with col2:

            hour = st.slider(
                "Transaction Hour",
                0, 23, 14
            )

            day = st.selectbox(
                "Day of Week",
                DAYS
            )

            foreign = st.checkbox(
                "Foreign Transaction"
            )

            expired = st.checkbox(
                "Expired Card"
            )

            strategy = st.selectbox(
                "Detection Strategy",
                [
                    "isolation_forest",
                    "minibatch_kmeans",
                    "combined_or",
                    "combined_and"
                ],
                format_func=lambda value: {
                    "isolation_forest": "Isolation Forest",
                    "minibatch_kmeans": "MiniBatch K-Means",
                    "combined_or": "Either Model Flags",
                    "combined_and": "Both Models Flag"
                }[value]
            )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        transaction = {
            "amount": float(amount),
            "hour": hour,
            "day_of_week": DAYS.index(day),
            "is_foreign": int(foreign),
            "is_refund": int(amount < 0),
            "card_expired": int(expired),
            "card_type": card_type,
            "mcc": MERCHANTS[merchant],
            "use_chip": method,
            "strategy": strategy
        }

        try:

            response = requests.post(
                f"{API_URL}/predict-ensemble",
                json=transaction,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

            if result["is_anomaly"]:

                st.warning(
                    "SUSPICIOUS — Verification recommended"
                )

            else:

                st.success(
                    "NO ANOMALY DETECTED"
                )

            st.markdown("**Individual Model Results**")

            for key, name in [
                ("isolation_forest", "Isolation Forest"),
                ("minibatch_kmeans", "MiniBatch K-Means")
            ]:

                flagged = result[key]["is_anomaly"]

                if flagged:

                    st.write(
                        f"**{name}:** :red[FLAGGED]"
                    )

                else:

                    st.write(
                        f"**{name}:** :green[NORMAL]"
                    )

        except requests.RequestException as error:

            st.error(str(error))


# Academic demonstration notice
st.divider()

st.caption(
    "FraudShield AI | Academic Machine Learning Project"
)

st.caption(
    "Historical simulation only. Model decisions do not "
    "guarantee that a transaction is legitimate or fraudulent."
)