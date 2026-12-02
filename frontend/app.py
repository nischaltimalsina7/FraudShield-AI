import streamlit as st
import requests
import pandas as pd
import pyarrow.parquet as pq

from pathlib import Path

# Configure dashboard
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

# Locate historical dataset
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "transactions_clean.parquet"

SIMULATION_START = pd.Timestamp("2019-01-01")

SIMULATION_FEATURES = [
    "amount",
    "hour",
    "day_of_week",
    "is_foreign",
    "is_refund",
    "card_expired",
    "card_type",
    "mcc",
    "use_chip"
]

SIMULATION_COLUMNS = [
    "id",
    "date",
    "is_fraud"
] + SIMULATION_FEATURES

# Initialize session state
if "transaction_history" not in st.session_state:
    st.session_state.transaction_history = []

if "simulation_running" not in st.session_state:
    st.session_state.simulation_running = False

if "simulation_index" not in st.session_state:
    st.session_state.simulation_index = 0

if "simulation_error" not in st.session_state:
    st.session_state.simulation_error = None

# Preserve simulation mode across pages
if "active_simulation_mode" not in st.session_state:
    st.session_state.active_simulation_mode = "Historical Replay"

# Configure merchant categories
MERCHANT_CATEGORIES = {
    "Grocery Store": 5411,
    "Restaurant": 5812,
    "Fast Food": 5814,
    "Gas Station": 5541,
    "Pharmacy": 5912,
    "Department Store": 5311,
    "Jewelry Store": 5944,
    "Clothing Store": 5651,
    "Electronics Store": 5732,
    "Hotel": 7011,
    "Airline": 4511,
    "Local Transportation": 4111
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


# Load historical transactions in batches
@st.cache_data
def load_simulation_data(limit=1000):

    parquet_file = pq.ParquetFile(DATA_PATH)

    transaction_parts = []
    collected = 0

    for batch in parquet_file.iter_batches(
        batch_size=100000,
        columns=SIMULATION_COLUMNS
    ):

        df = batch.to_pandas()

        test_df = df[df["date"] >= SIMULATION_START]

        if test_df.empty:
            continue

        remaining = limit - collected

        selected = test_df.head(remaining)

        transaction_parts.append(selected)

        collected += len(selected)

        if collected >= limit:
            break

    if not transaction_parts:
        return pd.DataFrame(columns=SIMULATION_COLUMNS)

    return pd.concat(
        transaction_parts,
        ignore_index=True
    )


# Load fraud-enriched demonstration data
@st.cache_data
def load_fraud_demo_data():

    parquet_file = pq.ParquetFile(DATA_PATH)

    normal_parts = []
    fraud_parts = []

    normal_count = 0
    fraud_count = 0

    for batch in parquet_file.iter_batches(
        batch_size=100000,
        columns=SIMULATION_COLUMNS
    ):

        df = batch.to_pandas()

        test_df = df[df["date"] >= SIMULATION_START]

        if test_df.empty:
            continue

        # Collect legitimate transactions
        if normal_count < 80:

            normal = test_df[
                test_df["is_fraud"] == 0
            ].head(80 - normal_count)

            normal_parts.append(normal)

            normal_count += len(normal)

        # Collect fraudulent transactions
        if fraud_count < 20:

            fraud = test_df[
                test_df["is_fraud"] == 1
            ].head(20 - fraud_count)

            fraud_parts.append(fraud)

            fraud_count += len(fraud)

        if normal_count >= 80 and fraud_count >= 20:
            break

    if not normal_parts and not fraud_parts:
        return pd.DataFrame(columns=SIMULATION_COLUMNS)

    # Combine and shuffle selected transactions
    demo_data = pd.concat(
        normal_parts + fraud_parts,
        ignore_index=True
    )

    return demo_data.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)


# Reset simulation state
def reset_simulation():

    st.session_state.simulation_running = False
    st.session_state.simulation_index = 0
    st.session_state.transaction_history = []
    st.session_state.simulation_error = None


# Update simulation mode and reset previous results
def change_simulation_mode():

    st.session_state.active_simulation_mode = (
        st.session_state.simulation_mode
    )

    reset_simulation()


# Process historical transaction through FastAPI
def process_simulation_transaction(row):

    transaction = {
        "amount": float(row["amount"]),
        "hour": int(row["hour"]),
        "day_of_week": int(row["day_of_week"]),
        "is_foreign": int(row["is_foreign"]),
        "is_refund": int(row["is_refund"]),
        "card_expired": int(row["card_expired"]),
        "card_type": str(row["card_type"]),
        "mcc": int(row["mcc"]),
        "use_chip": str(row["use_chip"])
    }

    # Request anomaly prediction
    response = requests.post(
        f"{API_URL}/predict-anomaly",
        json=transaction,
        timeout=10
    )

    response.raise_for_status()

    result = response.json()

    # Record prediction and historical fraud label
    return {
        "Transaction ID": int(row["id"]),
        "Date": str(row["date"]),
        "Amount": float(row["amount"]),
        "Card Type": str(row["card_type"]),
        "Merchant Code": int(row["mcc"]),
        "Transaction Method": str(row["use_chip"]),
        "Anomaly Score": result["anomaly_score"],
        "Anomaly Detected": result["is_anomaly"],
        "Actual Fraud": bool(row["is_fraud"]),
        "Recommendation": (
            "VERIFY" if result["is_anomaly"]
            else "NO ANOMALY"
        )
    }


# Sidebar navigation
st.sidebar.title("🛡️ FraudShield AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Transaction Analyzer",
        "Live Simulation",
        "Transaction History",
        "Model Analytics"
    ]
)

# Pause simulation when leaving the page
if page != "Live Simulation":
    st.session_state.simulation_running = False

# Check backend connection
backend_connected = False

try:

    response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    if response.status_code == 200:

        backend_connected = True
        st.sidebar.success("Backend Connected")

    else:

        st.sidebar.error("Backend Unavailable")

except requests.exceptions.RequestException:

    st.sidebar.error("Backend Disconnected")


# Overview page
if page == "Overview":

    st.title("🛡️ FraudShield AI")

    st.subheader(
        "Intelligent Payment Card Fraud Detection System"
    )

    st.write(
        "A machine learning system designed to identify "
        "suspicious credit, debit, and prepaid card transactions."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Dataset", "8.91M")
    col2.metric("Accuracy", "92.82%")
    col3.metric("ROC-AUC", "93.96%")
    col4.metric("Fraud Recall", "72.06%")

    st.caption(
        "Recorded payment card Isolation Forest test results."
    )

    st.divider()

    st.subheader("Detection Models")

    st.info("Payment Card Isolation Forest — Configured")

    st.warning("Supervised Learning — Pending Integration")

    st.info(
        "Isolation Forest identifies unusual transactions "
        "that may require further verification."
    )


# Manual transaction analyzer
elif page == "Transaction Analyzer":

    st.title("Transaction Analyzer")

    st.write(
        "Enter payment transaction details to identify "
        "potentially suspicious activity."
    )

    with st.form("transaction_form"):

        col1, col2 = st.columns(2)

        with col1:

            amount = st.number_input(
                "Transaction Amount ($)",
                value=100.0,
                step=1.0
            )

            card_type = st.selectbox(
                "Card Type",
                ["Credit", "Debit", "Debit (Prepaid)"]
            )

            merchant = st.selectbox(
                "Merchant Category",
                list(MERCHANT_CATEGORIES.keys())
            )

            transaction_method = st.selectbox(
                "Transaction Method",
                [
                    "Chip Transaction",
                    "Swipe Transaction",
                    "Online Transaction"
                ]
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

            is_foreign = st.checkbox(
                "Foreign Transaction"
            )

            card_expired = st.checkbox(
                "Expired Card"
            )

            st.caption(
                "Enter a negative amount for a refund."
            )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary"
        )

    # Prepare transaction features
    if submitted:

        transaction = {
            "amount": amount,
            "hour": hour,
            "day_of_week": DAYS.index(day),
            "is_foreign": int(is_foreign),
            "is_refund": int(amount < 0),
            "card_expired": int(card_expired),
            "card_type": card_type,
            "mcc": MERCHANT_CATEGORIES[merchant],
            "use_chip": transaction_method
        }

        # Send transaction to backend
        try:

            with st.spinner("Analyzing transaction..."):

                response = requests.post(
                    f"{API_URL}/predict-anomaly",
                    json=transaction,
                    timeout=10
                )

            if response.status_code == 200:

                result = response.json()

                st.divider()
                st.subheader("Analysis Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Anomaly Score",
                    f"{result['anomaly_score']:.4f}"
                )

                col2.metric(
                    "Anomaly Detected",
                    "Yes" if result["is_anomaly"] else "No"
                )

                if result["is_anomaly"]:

                    st.warning(
                        "VERIFY — Suspicious transaction. "
                        "Further verification recommended."
                    )

                else:

                    st.success(
                        "No unusual activity detected."
                    )

                st.caption(
                    "An anomaly score is not a fraud probability "
                    "or a final payment authorization decision."
                )

            else:

                st.error(
                    f"Prediction failed: {response.text}"
                )

        except requests.exceptions.RequestException:

            st.error("Unable to connect to the backend.")


# Live simulation page
elif page == "Live Simulation":

    st.title("Live Transaction Simulation")

    st.write(
        "Replay historical payment transactions "
        "and analyze them in real time."
    )

    st.caption(
        "Historical dataset replay — not live banking transactions."
    )

    if not DATA_PATH.exists():

        st.error("Historical transaction dataset not found.")

    else:

        # Select and preserve simulation mode
        simulation_modes = [
            "Historical Replay",
            "Fraud Demonstration"
        ]

        simulation_mode = st.selectbox(
            "Simulation Mode",
            simulation_modes,
            index=simulation_modes.index(
                st.session_state.active_simulation_mode
            ),
            key="simulation_mode",
            on_change=change_simulation_mode
        )
        # Load selected dataset
        with st.spinner("Loading historical transactions..."):

            if simulation_mode == "Fraud Demonstration":

                simulation_data = load_fraud_demo_data()

                st.warning(
                    "Fraud-enriched demonstration. "
                    "This sample does not represent "
                    "real-world fraud prevalence."
                )

            else:

                simulation_data = load_simulation_data()

                st.info(
                    "Historical transactions replayed "
                    "in their original order."
                )

        if simulation_data.empty:

            st.warning("No historical transactions available.")

        else:

            # Display selected dataset composition
            total_fraud = int(
                simulation_data["is_fraud"].sum()
            )

            total_normal = len(simulation_data) - total_fraud

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Dataset Size",
                len(simulation_data)
            )

            col2.metric(
                "Legitimate Transactions",
                total_normal
            )

            col3.metric(
                "Labeled Fraud Cases",
                total_fraud
            )

            st.divider()

            # Simulation controls
            col1, col2, col3 = st.columns(3)

            if col1.button("▶ Start", type="primary"):

                if not backend_connected:

                    st.session_state.simulation_error = (
                        "Start FastAPI before running the simulation."
                    )

                elif (
                    st.session_state.simulation_index
                    < len(simulation_data)
                ):

                    st.session_state.simulation_error = None
                    st.session_state.simulation_running = True

            if col2.button("⏸ Pause"):

                st.session_state.simulation_running = False

            if col3.button("🔄 Reset"):

                reset_simulation()

            # Refresh simulation every two seconds
            @st.fragment(
                run_every=(
                    2 if st.session_state.simulation_running
                    else None
                )
            )
            def simulation_dashboard():

                # Process the next transaction
                if st.session_state.simulation_running:

                    index = st.session_state.simulation_index

                    if index < len(simulation_data):

                        try:

                            row = simulation_data.iloc[index]

                            result = process_simulation_transaction(row)

                            st.session_state.transaction_history.append(
                                result
                            )

                            st.session_state.simulation_index += 1

                        except requests.exceptions.RequestException as error:

                            st.session_state.simulation_running = False

                            st.session_state.simulation_error = (
                                f"Simulation paused: {error}"
                            )

                            st.rerun()

                    if (
                        st.session_state.simulation_index
                        >= len(simulation_data)
                    ):

                        st.session_state.simulation_running = False

                        st.rerun()

                history = st.session_state.transaction_history

                # Calculate live statistics
                processed = len(history)

                anomalies = sum(
                    item["Anomaly Detected"]
                    for item in history
                )

                actual_fraud = sum(
                    item["Actual Fraud"]
                    for item in history
                )

                detected_fraud = sum(
                    item["Anomaly Detected"]
                    and item["Actual Fraud"]
                    for item in history
                )

                false_positives = sum(
                    item["Anomaly Detected"]
                    and not item["Actual Fraud"]
                    for item in history
                )

                missed_fraud = sum(
                    not item["Anomaly Detected"]
                    and item["Actual Fraud"]
                    for item in history
                )

                # Display live statistics
                col1, col2, col3 = st.columns(3)

                col1.metric("Processed", processed)

                col2.metric("Anomalies", anomalies)

                col3.metric("Actual Fraud", actual_fraud)

                col1, col2, col3 = st.columns(3)

                col1.metric("Fraud Detected", detected_fraud)

                col2.metric("False Positives", false_positives)

                col3.metric("Missed Fraud", missed_fraud)

                # Display simulation progress
                st.progress(
                    processed / len(simulation_data)
                )

                if st.session_state.simulation_error:

                    st.error(
                        st.session_state.simulation_error
                    )

                elif processed >= len(simulation_data):

                    st.success("Simulation Completed")

                elif st.session_state.simulation_running:

                    st.success("Simulation Running")

                else:

                    st.info("Simulation Paused")

                st.divider()

                # Display latest transaction
                st.subheader("Latest Transaction")

                if history:

                    latest = history[-1]

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric(
                        "Amount",
                        f"${latest['Amount']:.2f}"
                    )

                    col2.metric(
                        "Card Type",
                        latest["Card Type"]
                    )

                    col3.metric(
                        "Anomaly Score",
                        f"{latest['Anomaly Score']:.4f}"
                    )

                    col4.metric(
                        "Recommendation",
                        latest["Recommendation"]
                    )

                    # Compare prediction with actual label
                    if (
                        latest["Anomaly Detected"]
                        and latest["Actual Fraud"]
                    ):

                        st.success(
                            "True Positive — Fraud detected."
                        )

                    elif latest["Anomaly Detected"]:

                        st.warning(
                            "False Positive — Legitimate transaction flagged."
                        )

                    elif latest["Actual Fraud"]:

                        st.error(
                            "False Negative — Fraud was missed."
                        )

                    else:

                        st.success(
                            "True Negative — Legitimate transaction "
                            "not flagged."
                        )

                else:

                    st.info("Click Start to begin processing.")

                st.divider()

                # Display recent predictions
                st.subheader("Live Transaction Feed")

                if history:

                    st.dataframe(
                        pd.DataFrame(history[::-1][:20]),
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info("No transactions processed yet.")

            simulation_dashboard()


# Transaction history page
elif page == "Transaction History":

    st.title("Transaction History")

    st.write(
        "Review previously processed simulation transactions."
    )

    history = st.session_state.transaction_history

    if history:

        history_df = pd.DataFrame(history[::-1])

        st.caption(
    "Simulation Mode: "
    + st.session_state.active_simulation_mode
)

        st.metric(
            "Total Recorded Transactions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Export transaction history
        st.download_button(
            label="Download Transaction History",
            data=history_df.to_csv(index=False),
            file_name="fraudshield_transaction_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No transaction history available. "
            "Start the live simulation first."
        )


# Model analytics page
elif page == "Model Analytics":

    st.title("Model Analytics")

    st.write(
        "Evaluate the performance of the Payment Card "
        "Isolation Forest model."
    )

    # Recorded testing results
    st.header("Model Testing Performance")

    st.caption(
        "Results from 777,339 historical testing transactions."
    )

    tn = 720551
    fp = 55428
    fn = 380
    tp = 980

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)

    # Display classification metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("Fraud Precision", f"{precision:.2%}")
    col3.metric("Fraud Recall", f"{recall:.2%}")

    col1, col2, col3 = st.columns(3)

    col1.metric("F1 Score", f"{f1:.2%}")
    col2.metric("ROC-AUC", "93.96%")
    col3.metric("Average Precision", "2.58%")

    st.divider()

    # Display confusion matrix
    st.subheader("Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Normal", "Actual Fraud"],
        columns=["Predicted Normal", "Predicted Anomaly"]
    )

    st.dataframe(
        confusion_matrix,
        use_container_width=True
    )

    # Display prediction outcomes
    outcomes = pd.DataFrame({
        "Outcome": [
            "Fraud Detected",
            "Missed Fraud",
            "False Positives"
        ],
        "Transactions": [tp, fn, fp]
    })

    st.bar_chart(
        outcomes,
        x="Outcome",
        y="Transactions"
    )

    st.divider()

    # Model configuration
    st.header("Model Configuration")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Sample", "300,000")
    col2.metric("Input Features", "9")
    col3.metric("Anomaly Threshold", "0.36037")

    st.subheader("Model Input Features")

    feature_table = pd.DataFrame({
        "Feature": [
            "amount",
            "hour",
            "day_of_week",
            "is_foreign",
            "is_refund",
            "card_expired",
            "card_type",
            "mcc",
            "use_chip"
        ],
        "Description": [
            "Transaction amount",
            "Transaction hour",
            "Day of the week",
            "Foreign transaction status",
            "Refund status",
            "Card expiration status",
            "Credit, debit or prepaid card",
            "Merchant category code",
            "Payment transaction method"
        ]
    })

    st.dataframe(
        feature_table,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # Explain model strengths and limitations
    st.header("Model Interpretation")

    st.success(
        "The model detected approximately 72% "
        "of labeled fraudulent testing transactions."
    )

    st.warning(
        "Low fraud precision means many legitimate "
        "transactions are flagged as suspicious."
    )

    st.info(
        "Isolation Forest is a supporting anomaly "
        "detection model. Its predictions should not "
        "independently determine payment authorization."
    )

    st.divider()

    # Calculate current simulation performance
    st.header("Live Simulation Analytics")

    history = st.session_state.transaction_history

    if history:

        history_df = pd.DataFrame(history)

        actual = history_df["Actual Fraud"]
        predicted = history_df["Anomaly Detected"]

        live_tp = int((actual & predicted).sum())
        live_tn = int((~actual & ~predicted).sum())
        live_fp = int((~actual & predicted).sum())
        live_fn = int((actual & ~predicted).sum())

        total = len(history_df)

        live_accuracy = (live_tp + live_tn) / total

        live_precision = (
            live_tp / (live_tp + live_fp)
            if live_tp + live_fp > 0 else None
        )

        live_recall = (
            live_tp / (live_tp + live_fn)
            if live_tp + live_fn > 0 else None
        )

        live_f1 = (
            2 * live_tp / (2 * live_tp + live_fp + live_fn)
            if 2 * live_tp + live_fp + live_fn > 0 else None
        )

        # Format metrics safely
        def format_metric(value):
            return f"{value:.2%}" if value is not None else "N/A"

        st.metric("Processed Transactions", total)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", format_metric(live_accuracy))
        col2.metric("Precision", format_metric(live_precision))
        col3.metric("Recall", format_metric(live_recall))
        col4.metric("F1 Score", format_metric(live_f1))

        # Display live confusion matrix
        live_matrix = pd.DataFrame(
            [[live_tn, live_fp], [live_fn, live_tp]],
            index=["Actual Normal", "Actual Fraud"],
            columns=["Predicted Normal", "Predicted Anomaly"]
        )

        st.subheader("Simulation Confusion Matrix")

        st.dataframe(
            live_matrix,
            use_container_width=True
        )

        # Display simulation outcomes
        live_outcomes = pd.DataFrame({
            "Outcome": [
                "True Negative",
                "False Positive",
                "False Negative",
                "True Positive"
            ],
            "Transactions": [
                live_tn,
                live_fp,
                live_fn,
                live_tp
            ]
        })

        st.bar_chart(
            live_outcomes,
            x="Outcome",
            y="Transactions"
        )

        # Display anomaly scores over time
        st.subheader("Transaction Anomaly Scores")

        score_data = pd.DataFrame({
            "Anomaly Score": history_df["Anomaly Score"],
            "Threshold": 0.3603747086065238
        })

        st.line_chart(score_data)

        st.warning(
            "Simulation results depend on the selected "
            "sample and do not represent full model performance."
        )

    else:

        st.info(
            "Run the live simulation to view "
            "real-time performance analytics."
        )