from fastapi.testclient import TestClient
from backend.main import app
from backend.decision import make_decision
import backend.anomaly as anomaly
import pytest
import math

# Create a test client
client = TestClient(app)

# Define a normal payment transaction
normal_transaction = {
    "amount": 100,
    "hour": 14,
    "day_of_week": 0,
    "is_foreign": 0,
    "is_refund": 0,
    "card_expired": 0,
    "card_type": "Credit",
    "mcc": 5411,
    "use_chip": "Chip Transaction"
}


# Test home endpoint
def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


# Test health endpoint
def test_health():
    response = client.get("/health")
    assert response.status_code == 200


# Test transaction decision logic
def test_approve():
    assert make_decision(0.15) == "APPROVE"


def test_verify():
    assert make_decision(0.65) == "VERIFY"


def test_deny():
    assert make_decision(0.95) == "DENY"


# Test decision boundaries
def test_approve_boundary():
    assert make_decision(0.39) == "APPROVE"


def test_verify_boundary():
    assert make_decision(0.40) == "VERIFY"


def test_upper_verify_boundary():
    assert make_decision(0.79) == "VERIFY"


def test_deny_boundary():
    assert make_decision(0.80) == "DENY"


# Test normal transaction prediction
@pytest.mark.skipif(
    anomaly.model is None,
    reason="Trained Isolation Forest model is unavailable"
)
def test_normal_transaction():

    response = client.post(
        "/predict-anomaly",
        json=normal_transaction
    )

    assert response.status_code == 200
    assert response.json()["is_anomaly"] is False


# Test suspicious credit, debit and prepaid transactions
@pytest.mark.skipif(
    anomaly.model is None,
    reason="Trained Isolation Forest model is unavailable"
)
@pytest.mark.parametrize(
    "card_type",
    ["Credit", "Debit", "Debit (Prepaid)"]
)
def test_anomalous_transaction(card_type):

    transaction = normal_transaction.copy()

    transaction.update({
        "amount": 4500,
        "hour": 3,
        "day_of_week": 6,
        "is_foreign": 1,
        "card_type": card_type,
        "mcc": 5311,
        "use_chip": "Online Transaction"
    })

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 200
    assert response.json()["is_anomaly"] is True


# Test prediction response and threshold consistency
@pytest.mark.skipif(
    anomaly.model is None,
    reason="Trained Isolation Forest model is unavailable"
)
def test_prediction_response():

    response = client.post(
        "/predict-anomaly",
        json=normal_transaction
    )

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result["anomaly_score"], (int, float))
    assert math.isfinite(result["anomaly_score"])
    assert isinstance(result["is_anomaly"], bool)

    assert result["is_anomaly"] == (
        result["anomaly_score"] >= anomaly.threshold
    )


# Test invalid transaction hours
@pytest.mark.parametrize("hour", [-1, 24, 25])
def test_invalid_hour(hour):

    transaction = normal_transaction.copy()
    transaction["hour"] = hour

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 422


# Test invalid day of week
@pytest.mark.parametrize("day", [-1, 7])
def test_invalid_day(day):

    transaction = normal_transaction.copy()
    transaction["day_of_week"] = day

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 422


# Test invalid card type
def test_invalid_card_type():

    transaction = normal_transaction.copy()
    transaction["card_type"] = "Unknown Card"

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 422


# Test invalid transaction method
def test_invalid_transaction_method():

    transaction = normal_transaction.copy()
    transaction["use_chip"] = "Invalid Method"

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 422


# Test invalid merchant category codes
@pytest.mark.parametrize("mcc", [-1, 10000])
def test_invalid_mcc(mcc):

    transaction = normal_transaction.copy()
    transaction["mcc"] = mcc

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 422


# Test invalid binary feature values
@pytest.mark.parametrize(
    "feature",
    ["is_foreign", "is_refund", "card_expired"]
)
def test_invalid_binary_feature(feature):

    transaction = normal_transaction.copy()
    transaction[feature] = 2

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 422


# Test missing required features
@pytest.mark.parametrize(
    "feature",
    list(normal_transaction.keys())
)
def test_missing_feature(feature):

    transaction = normal_transaction.copy()
    del transaction[feature]

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 422


# Test refund transaction support
@pytest.mark.skipif(
    anomaly.model is None,
    reason="Trained Isolation Forest model is unavailable"
)
def test_refund_transaction():

    transaction = normal_transaction.copy()

    transaction.update({
        "amount": -75,
        "is_refund": 1
    })

    response = client.post(
        "/predict-anomaly",
        json=transaction
    )

    assert response.status_code == 200
    assert "anomaly_score" in response.json()
    assert "is_anomaly" in response.json()


# Test prediction when the model is unavailable
def test_missing_model(monkeypatch):

    monkeypatch.setattr(anomaly, "model", None)

    response = client.post(
        "/predict-anomaly",
        json=normal_transaction
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Isolation Forest model is unavailable"
    )