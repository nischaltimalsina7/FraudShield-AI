from fastapi import FastAPI, HTTPException

from backend.schemas import (
    TransactionInput,
    AnomalyInput,
    EnsembleInput,
    HybridInput,
    AdvancedInput,
    CombinedInput
)

from backend import supervised, anomaly, clustering
from backend.decision import make_decision
from backend.anomaly import predict_anomaly
from backend.clustering import predict_clustering
from backend.ensemble import predict_ensemble
from backend.supervised import predict_supervised
from backend.hybrid import predict_hybrid
from backend import advanced
import threading


# Load Saul's models in the background so the first request is fast
def _warm_up():

    try:
        advanced._load()

    except Exception as error:
        print(f"Saul's models not loaded: {error}")


threading.Thread(target=_warm_up, daemon=True).start()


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


# Saul's models (ensemble + individual models) on a real test transaction
@app.post("/predict-advanced")
def advanced_prediction(transaction: AdvancedInput):

    try:
        return advanced.predict_advanced(
            transaction.transaction_id
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


# Both decision systems on the same transaction
@app.post("/predict-combined")
def combined_prediction(transaction: CombinedInput):

    data = transaction.model_dump()

    transaction_id = data.pop("transaction_id")

    try:
        hybrid = predict_hybrid(data)

    except (RuntimeError, ValueError) as error:
        hybrid = {"error": str(error)}

    try:
        ensemble = advanced.predict_advanced(transaction_id)

    except (RuntimeError, ValueError) as error:
        ensemble = {"error": str(error)}

    if "error" in hybrid and "error" in ensemble:
        raise HTTPException(
            status_code=503,
            detail=f"Hybrid: {hybrid['error']} | Ensemble: {ensemble['error']}"
        )

    return {
        "transaction_id": transaction_id,
        "hybrid": hybrid,
        "ensemble": ensemble
    }


# Which model sets are loaded
@app.get("/models-status")
def models_status():

    return {
        "hybrid": {
            "logistic": supervised.logistic_bundle is not None,
            "lightgbm": supervised.lightgbm_bundle is not None,
            "isolation_forest": anomaly.model is not None,
            "minibatch_kmeans": clustering.model is not None
        },
        "ensemble_loaded": advanced.is_ready()
    }


# Both systems on a real test transaction, looked up by id
@app.post("/predict-by-id")
def predict_by_id(transaction: AdvancedInput):

    try:
        fields, info = advanced.hybrid_fields(
            transaction.transaction_id
        )

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    result = combined_prediction(
        CombinedInput(**fields, transaction_id=transaction.transaction_id)
    )

    return {**result, "transaction": {**fields, **info}}


# Pick a random real test transaction (fraud or legitimate)
@app.get("/random-test-id")
def random_test_id(fraud: bool = False):

    try:
        return {
            "transaction_id": advanced.random_test_id(fraud)
        }

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))
