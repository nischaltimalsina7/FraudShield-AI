from fastapi.testclient import TestClient
from backend.main import app
from backend.decision import make_decision
import backend.anomaly as anomaly
import pytest

# Create a test client
client = TestClient(app)

# Test home endpoint
def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"

# Test health endpoint
def test_health():
    response = client.get("/health")
    assert response.status_code == 200

# Test low-risk transactions
def test_approve():
    assert make_decision(0.15) == "APPROVE"

# Test medium-risk transactions
def test_verify():
    assert make_decision(0.65) == "VERIFY"

# Test high-risk transactions
def test_deny():
    assert make_decision(0.95) == "DENY"

# Test the approval boundary
def test_approve_boundary():
    assert make_decision(0.39) == "APPROVE"

# Test the verification boundary
def test_verify_boundary():
    assert make_decision(0.40) == "VERIFY"

# Test the upper verification boundary
def test_upper_verify_boundary():
    assert make_decision(0.79) == "VERIFY"

# Test the denial boundary
def test_deny_boundary():
    assert make_decision(0.80) == "DENY"

# Define a normal transaction
normal_transaction = {
    "amount": 100,
    "hour": 14,
    "day_of_week": 2,
    "is_online": 0,
    "has_error": 0,
    "credit_limit": 5000,
    "credit_score": 720,
    "amount_to_limit": 0.02,
    "is_refund": 0,
    "is_foreign": 0,
    "card_expired": 0
}

@pytest.mark.skipif(
    anomaly.model is None,
    reason="Trained Isolation Forest model is unavailable"
)

# Test normal transaction prediction
def test_normal_transaction():
    response = client.post(
        "/predict-anomaly", json=normal_transaction
    )
    assert response.status_code == 200
    assert response.json()["is_anomaly"] is False

@pytest.mark.skipif(
    anomaly.model is None,
    reason="Trained Isolation Forest model is unavailable"
)

# Test unusual transaction prediction
def test_anomalous_transaction():
    transaction = normal_transaction.copy()
    transaction.update({
        "amount": 9500,
        "hour": 3,
        "day_of_week": 6,
        "is_online": 1,
        "has_error": 1,
        "credit_limit": 10000,
        "credit_score": 420,
        "amount_to_limit": 0.95,
        "is_foreign": 1,
        "card_expired": 1
    })

    response = client.post(
        "/predict-anomaly", json=transaction
    )
    assert response.status_code == 200
    assert response.json()["is_anomaly"] is True

# Test invalid transaction hour
def test_invalid_hour():
    transaction = normal_transaction.copy()
    transaction["hour"] = 25

    response = client.post(
        "/predict-anomaly", json=transaction
    )
    assert response.status_code == 422

# Test invalid credit limit
def test_invalid_credit_limit():
    transaction = normal_transaction.copy()
    transaction["credit_limit"] = -5000

    response = client.post(
        "/predict-anomaly", json=transaction
    )
    assert response.status_code == 422

# Test missing required feature
def test_missing_feature():
    transaction = normal_transaction.copy()
    del transaction["amount"]

    response = client.post(
        "/predict-anomaly", json=transaction
    )
    assert response.status_code == 422

    # Test prediction when the model is unavailable
def test_missing_model(monkeypatch):
    monkeypatch.setattr(anomaly, "model", None)

    response = client.post(
        "/predict-anomaly", json=normal_transaction
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Isolation Forest model is unavailable"
    )