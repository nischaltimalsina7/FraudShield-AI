import streamlit as st
import requests
import pandas as pd
import pyarrow.parquet as pq

from pathlib import Path


# Application configuration
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="centered"
)

API_URL = "http://127.0.0.1:8000"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "transactions_clean.parquet"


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


# Load historical transactions for demonstration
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

    # Collect test transactions without loading the full dataset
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

        # Collect fraud cases across the historical test period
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


# Convert dataset values into JSON-compatible types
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
        "LightGBM risk score",
        f"{result['risk_score']:.4f}"
    )

    col2.metric(
        "Suspicious model votes",
        f"{result['suspicious_votes']} / 4"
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


st.divider()


# Automated transaction screening
st.subheader("Automated Transaction Screening")

st.caption(
    "Replay historical transactions through "
    "four machine learning models."
)

st.caption(
    "This demonstration intentionally includes more fraud "
    "cases than real transaction traffic."
)


# Load demonstration transactions
try:

    with st.spinner("Loading historical transactions..."):

        transactions = load_transactions()

except Exception as error:

    st.error(str(error))

    st.stop()


# Screening controls
start_col, stop_col, reset_col = st.columns(3)

if start_col.button(
    "▶ Start",
    use_container_width=True,
    disabled=(
        st.session_state.screening_running
        or st.session_state.screening_index >= len(transactions)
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


# Refresh automated screening every two seconds
@st.fragment(
    run_every=(
        2 if st.session_state.screening_running else None
    )
)
def automated_screening():

    history = st.session_state.screening_history

    # Process the next historical transaction
    if st.session_state.screening_running:

        index = st.session_state.screening_index

        if index < len(transactions):

            row = transactions.iloc[index]

            try:

                transaction = prepare_transaction(row)

                result = analyze_transaction(transaction)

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

                st.session_state.screening_error = str(error)

                st.session_state.screening_running = False

                st.rerun()

        if (
            st.session_state.screening_index
            >= len(transactions)
        ):

            st.session_state.screening_running = False

            st.rerun()


    # Display transaction counters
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

    if st.session_state.screening_error:

        st.error(st.session_state.screening_error)

    if not history:

        st.info(
            "Click Start to begin automated fraud screening."
        )

        return


    # Display the most recent transaction
    current = history[-1]

    st.divider()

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
        f"**Payment method:** {current['Method']}"
    )

    st.write(
        f"**Merchant category:** {current['Merchant']}"
    )

    show_decision(current["Result"])

    show_model_predictions(current["Result"])


    # Compare prediction with the historical label
    st.divider()

    st.markdown("**Actual Historical Label**")

    if current["Actual"] == "Fraudulent":

        st.markdown(":red[FRAUDULENT TRANSACTION]")

    else:

        st.markdown(":green[LEGITIMATE TRANSACTION]")

    predicted_fraud = (
        current["Decision"] != "APPROVE"
    )

    actual_fraud = (
        current["Actual"] == "Fraudulent"
    )

    if predicted_fraud == actual_fraud:

        st.caption("Detection matches the historical label.")

    else:

        st.caption(
            "Detection differs from the historical label."
        )


    # Display recent transaction history
    st.divider()

    st.subheader("Recent Transactions")

    recent = pd.DataFrame(
        history[-5:][::-1]
    )

    recent = recent[
        ["Amount", "Card", "Decision", "Actual"]
    ].copy()

    recent["Amount"] = recent["Amount"].apply(
        lambda amount: f"${amount:,.2f}"
    )

    st.dataframe(
        recent,
        hide_index=True,
        use_container_width=True
    )

    if len(history) >= len(transactions):

        st.success("Automated screening completed.")


automated_screening()


# Optional manual anomaly detection
st.divider()

with st.expander("Manual Transaction Screening"):

    st.caption(
        "Manual screening uses the two unsupervised models "
        "because full customer information is not provided."
    )

    with st.form("manual_transaction"):

        amount = st.number_input(
            "Transaction Amount ($)",
            value=100.0,
            step=1.0
        )

        card_type = st.selectbox(
            "Card Type",
            ["Credit", "Debit", "Debit (Prepaid)"]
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
            "strategy": "isolation_forest"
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

            for key, name in [
                ("isolation_forest", "Isolation Forest"),
                ("minibatch_kmeans", "MiniBatch K-Means")
            ]:

                flagged = result[key]["is_anomaly"]

                status = "FLAGGED" if flagged else "NORMAL"

                st.write(f"**{name}:** {status}")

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