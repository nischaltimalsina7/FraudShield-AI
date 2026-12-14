import threading

from fastapi import FastAPI, HTTPException
from backend import advanced
from backend.unified import (
    predict_unified,
    load_unsupervised_models
)


# Initialize application
app = FastAPI(
    title="FraudShield AI",
    description="Unified Payment Card Fraud Detection System"
)


# Load trained models
def warm_up():

    try:
        advanced._load()
        load_unsupervised_models()

    except Exception as error:
        print(f"Model loading failed: {error}")


threading.Thread(
    target=warm_up,
    daemon=True
).start()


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


# Select a historical transaction
@app.get("/random-test-id")
def random_test_id(fraud: bool = False):

    try:
        return {
            "transaction_id": advanced.random_test_id(fraud)
        }

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# Unified six-model prediction
@app.post("/predict-unified/{transaction_id}")
def unified_prediction(transaction_id: int):

    try:
        return predict_unified(transaction_id)

    except KeyError:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found"
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )