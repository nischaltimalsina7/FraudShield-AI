from fastapi import FastAPI, HTTPException

from backend.decision import make_decision

from backend.schemas import (
    TransactionInput,
    AnomalyInput,
    EnsembleInput
)

from backend.anomaly import predict_anomaly
from backend.clustering import predict_clustering
from backend.ensemble import predict_ensemble


# Initialize the FastAPI application
app = FastAPI(title="FraudShield AI")


# Application home endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to FraudShield AI",
        "status": "running"
    }


# Check backend availability
@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# Receive transactions for future supervised integration
@app.post("/predict")
def predict_transaction(transaction: TransactionInput):

    return {
        "message": "Transaction received successfully",
        "transaction": transaction.model_dump(),
        "fraud_probability": None,
        "anomaly_score": None,
        "decision": "MODEL_NOT_CONNECTED"
    }


# Test transaction decision thresholds
@app.get("/test-decision")
def test_decision(fraud_probability: float):

    if not 0 <= fraud_probability <= 1:
        return {
            "error": "Probability must be between 0 and 1"
        }

    return {
        "fraud_probability": fraud_probability,
        "decision": make_decision(fraud_probability)
    }


# Analyze transactions using Isolation Forest
@app.post("/predict-anomaly")
def analyze_anomaly(transaction: AnomalyInput):

    try:
        return predict_anomaly(
            transaction.model_dump()
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# Analyze transactions using MiniBatch K-Means
@app.post("/predict-clustering")
def analyze_clustering(transaction: AnomalyInput):

    try:
        return predict_clustering(
            transaction.model_dump()
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# Analyze transactions using both unsupervised models
@app.post("/predict-ensemble")
def analyze_ensemble(transaction: EnsembleInput):

    try:
        return predict_ensemble(
            transaction.model_dump(
                exclude={"strategy"}
            ),
            strategy=transaction.strategy
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )