
from backend.decision import make_decision
# Import FastAPI to create our backend application.

from backend.schemas import AnomalyInput
from backend.anomaly import predict_anomaly

from fastapi import FastAPI
# Import transaction schema
from backend.schemas import TransactionInput

# Create an application named "app".
# Uvicorn will look for this variable.
app = FastAPI(title="FraudShield AI")

from fastapi import HTTPException



# Run the home function when someone visits "/".
@app.get("/")
def home():

    # Return a welcome message in JSON format.
    return {
        "message": "Welcome to FraudShield AI",
        "status": "running"
    }


# Check whether our backend is working.
@app.get("/health")
def health():

    # Return the health status.
    return {
        "status": "healthy"
    }


# Receive and validate transaction data
@app.post("/predict")
def predict_transaction(transaction: TransactionInput):
    {
  "amount": 250.50,
  "merchant_category": "electronics",
  "transaction_hour": 22,
  "card_type": "debit"
}

    # Return received data (ML model not connected yet)
    return {
        "message": "Transaction received successfully",
        "transaction": transaction.model_dump(),
        "fraud_probability": None,
        "anomaly_score": None,
        "decision": "MODEL_NOT_CONNECTED"
    }

# Test transaction decision logic
@app.get("/test-decision")
def test_decision(fraud_probability: float):

    if not 0 <= fraud_probability <= 1:
        return {"error": "Probability must be between 0 and 1"}

    return {
        "fraud_probability": fraud_probability,
        "decision": make_decision(fraud_probability)
    }

# Analyze transaction anomalies
@app.post("/predict-anomaly")
def analyze_anomaly(transaction: AnomalyInput):
    try:
        return predict_anomaly(transaction.model_dump())

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )