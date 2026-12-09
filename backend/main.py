from fastapi import FastAPI, HTTPException

from backend.schemas import (
    TransactionInput,
    AnomalyInput,
    EnsembleInput,
    HybridInput
)

from backend.decision import make_decision
from backend.anomaly import predict_anomaly
from backend.clustering import predict_clustering
from backend.ensemble import predict_ensemble
from backend.supervised import predict_supervised
from backend.hybrid import predict_hybrid


# Initialize FastAPI application
app = FastAPI(
    title="FraudShield AI",
    description="Intelligent Payment Card Fraud Detection System"
)


# Welcome endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to FraudShield AI",
        "status": "running"
    }


# Check API health
@app.get("/health")
def health():

    return {"status": "healthy"}


# Test original decision logic
@app.get("/test-decision")
def test_decision(fraud_probability: float):

    if not 0 <= fraud_probability <= 1:
        return {
            "error": "Fraud probability must be between 0 and 1"
        }

    return {
        "fraud_probability": fraud_probability,
        "decision": make_decision(fraud_probability)
    }


# Preserve original prediction endpoint
@app.post("/predict")
def predict(transaction: TransactionInput):

    return {
        "message": "Prediction endpoint is ready",
        "transaction": transaction.model_dump()
    }


# Isolation Forest prediction
@app.post("/predict-anomaly")
def anomaly_prediction(transaction: AnomalyInput):

    try:
        return predict_anomaly(
            transaction.model_dump()
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# MiniBatch K-Means prediction
@app.post("/predict-clustering")
def clustering_prediction(transaction: AnomalyInput):

    try:
        return predict_clustering(
            transaction.model_dump()
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# Combined unsupervised prediction
@app.post("/predict-ensemble")
def ensemble_prediction(transaction: EnsembleInput):

    try:
        return predict_ensemble(
            transaction.model_dump(exclude={"strategy"}),
            strategy=transaction.strategy
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# Combined supervised prediction
@app.post("/predict-supervised")
def supervised_prediction(transaction: HybridInput):

    try:
        return predict_supervised(
            transaction.model_dump()
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


# Final hybrid fraud detection and decision
@app.post("/predict-hybrid")
def hybrid_prediction(transaction: HybridInput):

    try:
        return predict_hybrid(
            transaction.model_dump()
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )