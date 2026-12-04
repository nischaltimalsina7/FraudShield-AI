import streamlit as st
import requests
import pandas as pd
import pyarrow.parquet as pq

from pathlib import Path

# Configure application
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="centered"
)

API_URL = "http://127.0.0.1:8000"

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "transactions_clean.parquet"
)

FEATURES = [
    "amount", "hour", "day_of_week",
    "is_foreign", "is_refund", "card_expired",
    "card_type", "mcc", "use_chip"
]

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
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

# Initialize screening state
if "screening_running" not in st.session_state:
    st.session_state.screening_running = False

if "screening_history" not in st.session_state:
    st.session_state.screening_history = []

if "screening_error" not in st.session_state:
    st.session_state.screening_error = None

if "screening_index" not in st.session_state:
    st.session_state.screening_index = 0


# Load demonstration transactions
@st.cache_data
def load_transactions():

    parquet = pq.ParquetFile(DATA_PATH)

    normal_parts = []
    fraud_parts = []

    normal_count = 0
    fraud_count = 0

    for batch in parquet.iter_batches(
        batch_size=100000,
        columns=FEATURES + ["date", "is_fraud", "id"]
    ):

        df = batch.to_pandas()

        # Use historical testing transactions only
        df = df[df["date"] >= pd.Timestamp("2019-01-01")]

        if normal_count < 80:

            normal = df[df["is_fraud"] == 0].head(
                80 - normal_count
            )

            normal_parts.append(normal)
            normal_count += len(normal)

        if fraud_count < 20:

            fraud = df[df["is_fraud"] == 1].head(
                20 - fraud_count
            )

            fraud_parts.append(fraud)
            fraud_count += len(fraud)

        if normal_count >= 80 and fraud_count >= 20:
            break

    if normal_count + fraud_count == 0:
        return pd.DataFrame()

    # Randomize transaction order
    return pd.concat(
        normal_parts + fraud_parts,
        ignore_index=True
    ).sample(frac=1).reset_index(drop=True)


# Request prediction from both models
def analyze_transaction(transaction):

    payload = {
        **transaction,
        "strategy": "isolation_forest"
    }

    response = requests.post(
        f"{API_URL}/predict-ensemble",
        json=payload,
        timeout=10
    )

    response.raise_for_status()

    return response.json()


# Display transaction recommendation
def show_result(result):

    if result["is_anomaly"]:
        st.warning("⚠️ SUSPICIOUS — VERIFY TRANSACTION")
    else:
        st.success("✅ NO ANOMALY DETECTED")

    col1, col2 = st.columns(2)

    col1.metric(
        "Isolation Forest",
        "Flagged"
        if result["isolation_forest"]["is_anomaly"]
        else "Not Flagged"
    )

    col2.metric(
        "MiniBatch K-Means",
        "Flagged"
        if result["minibatch_kmeans"]["is_anomaly"]
        else "Not Flagged"
    )


# Application heading
st.title("🛡️ FraudShield AI")

st.caption(
    "Intelligent Payment Card Fraud Detection System"
)

# Check backend connection
try:

    response = requests.get(
        f"{API_URL}/health",
        timeout=3
    )

    if response.status_code == 200:
        st.success("● System Online")
    else:
        st.error("● System Unavailable")

except requests.exceptions.RequestException:

    st.error("● Backend Disconnected")

st.divider()


# Automated transaction screening
st.subheader("Automated Transaction Screening")

st.caption(
    "Historical fraud-enriched demonstration. "
    "A transaction is screened every two seconds."
)

if not DATA_PATH.exists():

    st.error("Historical dataset not found.")

else:

    with st.spinner("Loading transactions..."):
        transactions = load_transactions()

    if transactions.empty:

        st.warning("No transactions available.")

    else:

        col1, col2, col3 = st.columns(3)

        if col1.button("▶ Start", type="primary"):

            if st.session_state.screening_index < len(transactions):

                st.session_state.screening_running = True
                st.session_state.screening_error = None

        if col2.button("⏸ Stop"):

            st.session_state.screening_running = False

        if col3.button("🔄 Reset"):

            st.session_state.screening_running = False
            st.session_state.screening_history = []
            st.session_state.screening_index = 0
            st.session_state.screening_error = None

            load_transactions.clear()
            st.rerun()

        # Automatically screen transactions
        @st.fragment(
            run_every=2
            if st.session_state.screening_running
            else None
        )
        def automated_screening():

            history = st.session_state.screening_history

            if st.session_state.screening_running:

                index = st.session_state.screening_index

                if index < len(transactions):

                    row = transactions.iloc[index]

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

                    try:

                        result = analyze_transaction(transaction)

                        history.append({
                            "ID": int(row["id"]),
                            "Amount": float(row["amount"]),
                            "Card": str(row["card_type"]),
                            "Method": str(row["use_chip"]),
                            "Merchant": int(row["mcc"]),
                            "Actual Fraud": bool(row["is_fraud"]),
                            "Flagged": result["is_anomaly"],
                            "Result": result
                        })

                        st.session_state.screening_index += 1

                    except requests.exceptions.RequestException as error:

                        st.session_state.screening_running = False

                        st.session_state.screening_error = str(error)

                        st.rerun()

                if st.session_state.screening_index >= len(transactions):

                    st.session_state.screening_running = False
                    st.rerun()

            # Display screening totals
            flagged = sum(item["Flagged"] for item in history)

            col1, col2, col3 = st.columns(3)

            col1.metric("Processed", len(history))
            col2.metric("Not Flagged", len(history) - flagged)
            col3.metric("Suspicious", flagged)

            if st.session_state.screening_error:

                st.error(st.session_state.screening_error)

            elif len(history) >= len(transactions):

                st.success("Screening completed. Reset to restart.")

            elif st.session_state.screening_running:

                st.caption("● Screening transactions...")

            else:

                st.caption("Screening paused.")

            # Display current transaction
            if history:

                latest = history[-1]

                st.markdown("#### Current Transaction")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Amount",
                    f"${latest['Amount']:,.2f}"
                )

                col2.metric("Card Type", latest["Card"])

                st.write(
                    f"**Payment Method:** {latest['Method']}"
                )

                st.write(
                    f"**Merchant Code:** {latest['Merchant']}"
                )

                show_result(latest["Result"])

                # Compare prediction with historical label
                actual = latest["Actual Fraud"]
                predicted = latest["Flagged"]

                st.write(
                    "**Actual Transaction:** "
                    + ("Fraudulent" if actual else "Legitimate")
                )

                if actual == predicted:
                    st.caption("Prediction matches historical label.")
                else:
                    st.caption("Prediction differs from historical label.")

                # Display five recent transactions
                st.markdown("#### Recent Transactions")

                recent = pd.DataFrame([
                    {
                        "Amount": f"${item['Amount']:,.2f}",
                        "Card": item["Card"],
                        "Prediction": (
                            "VERIFY" if item["Flagged"]
                            else "NO ANOMALY"
                        ),
                        "Actual": (
                            "Fraud" if item["Actual Fraud"]
                            else "Legitimate"
                        )
                    }
                    for item in history[::-1][:5]
                ])

                st.dataframe(
                    recent,
                    hide_index=True,
                    use_container_width=True
                )

        automated_screening()

st.divider()


# Optional manual transaction screening
with st.expander("Manual Transaction Screening"):

    with st.form("manual_form"):

        col1, col2 = st.columns(2)

        with col1:

            amount = st.number_input(
                "Transaction Amount ($)",
                value=100.0
            )

            card = st.selectbox(
                "Card Type",
                ["Credit", "Debit", "Debit (Prepaid)"]
            )

            merchant = st.selectbox(
                "Merchant Category",
                list(MERCHANTS.keys())
            )

            method = st.selectbox(
                "Payment Method",
                [
                    "Chip Transaction",
                    "Online Transaction",
                    "Swipe Transaction"
                ]
            )

        with col2:

            hour = st.slider("Transaction Hour", 0, 23, 14)

            day = st.selectbox("Day of Week", DAYS)

            foreign = st.checkbox("Foreign Transaction")

            expired = st.checkbox("Expired Card")

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        transaction = {
            "amount": amount,
            "hour": hour,
            "day_of_week": DAYS.index(day),
            "is_foreign": int(foreign),
            "is_refund": int(amount < 0),
            "card_expired": int(expired),
            "card_type": card,
            "mcc": MERCHANTS[merchant],
            "use_chip": method
        }

        try:

            result = analyze_transaction(transaction)

            show_result(result)

        except requests.exceptions.RequestException as error:

            st.error(f"Analysis failed: {error}")

st.divider()

st.caption(
    "FraudShield AI | AI-Powered Payment Security"
)

st.caption(
    "Anomaly predictions support fraud screening "
    "and do not guarantee transaction legitimacy."
)