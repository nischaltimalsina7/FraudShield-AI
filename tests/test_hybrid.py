import pytest

from fastapi.testclient import TestClient
from backend.main import app

import backend.hybrid as hybrid


client = TestClient(app)


# Valid transaction input for software testing
@pytest.fixture
def transaction():

    return {
        "amount": 100.0,
        "hour": 14,
        "day_of_week": 2,
        "month": 6,
        "is_foreign": 0,
        "is_refund": 0,
        "card_expired": 0,
        "has_chip": 1,
        "card_type": "Credit",
        "card_brand": "Visa",
        "mcc": 5411,
        "use_chip": "Chip Transaction",
        "merchant_state": "NY",
        "current_age": 35,
        "yearly_income": 50000,
        "total_debt": 10000,
        "credit_score": 720,
        "num_credit_cards": 2
    }


# Simulate individual model predictions
def mock_models(monkeypatch, votes, risk_score):

    monkeypatch.setattr(
        hybrid,
        "predict_supervised",
        lambda transaction: {
            "logistic": {
                "risk_score": 0.999 if votes[0] else 0.1,
                "is_fraud": votes[0]
            },
            "lightgbm": {
                "risk_score": risk_score,
                "is_fraud": votes[1]
            }
        }
    )

    monkeypatch.setattr(
        hybrid,
        "predict_anomaly",
        lambda transaction: {
            "anomaly_score": 0.5,
            "is_anomaly": votes[2]
        }
    )

    monkeypatch.setattr(
        hybrid,
        "predict_clustering",
        lambda transaction: {
            "anomaly_score": 2.0,
            "is_anomaly": votes[3]
        }
    )


# Test all major decision conditions
@pytest.mark.parametrize(
    "votes, risk_score, expected",
    [
        ([False, False, False, False], 0.01, "APPROVE"),
        ([True, False, False, False], 0.01, "APPROVE"),
        ([True, True, False, False], 0.50, "APPROVE"),
        ([True, True, True, False], 0.50, "VERIFY"),
        ([True, True, True, True], 0.70, "VERIFY"),
        ([True, True, True, True], 0.95, "DENY"),
        ([True, True, False, False], 0.95, "APPROVE"),
        ([True, False, True, True], 0.01, "VERIFY")
    ]
)
def test_hybrid_decisions(
    monkeypatch, transaction, votes, risk_score, expected
):

    mock_models(monkeypatch, votes, risk_score)

    response = client.post(
        "/predict-hybrid",
        json=transaction
    )

    assert response.status_code == 200

    result = response.json()

    assert result["decision"] == expected
    assert result["suspicious_votes"] == sum(votes)
    assert result["total_models"] == 4
    assert result["is_suspicious"] == (sum(votes) >= 3)


# Test the exact denial threshold
@pytest.mark.parametrize(
    "offset, expected",
    [
        (-0.000001, "VERIFY"),
        (0, "DENY"),
        (0.000001, "DENY")
    ]
)
def test_denial_boundary(
    monkeypatch, transaction, offset, expected
):

    threshold = hybrid.config["deny_threshold"]

    mock_models(
        monkeypatch,
        [True, True, True, True],
        threshold + offset
    )

    response = client.post(
        "/predict-hybrid",
        json=transaction
    )

    assert response.status_code == 200
    assert response.json()["decision"] == expected


# Test missing required transaction features
@pytest.mark.parametrize(
    "feature",
    [
        "amount",
        "hour",
        "card_type",
        "month",
        "credit_score",
        "yearly_income",
        "merchant_state",
        "card_brand",
        "has_chip"
    ]
)
def test_missing_features(transaction, feature):

    transaction.pop(feature)

    response = client.post(
        "/predict-hybrid",
        json=transaction
    )

    assert response.status_code == 422


# Test invalid transaction values
@pytest.mark.parametrize(
    "feature, value",
    [
        ("hour", 24),
        ("month", 13),
        ("month", 0),
        ("day_of_week", 7),
        ("has_chip", 2),
        ("is_foreign", 2),
        ("card_type", "Invalid"),
        ("mcc", -1)
    ]
)
def test_invalid_features(transaction, feature, value):

    transaction[feature] = value

    response = client.post(
        "/predict-hybrid",
        json=transaction
    )

    assert response.status_code == 422


# Test missing decision configuration
def test_missing_config(monkeypatch, transaction):

    monkeypatch.setattr(hybrid, "config", None)

    response = client.post(
        "/predict-hybrid",
        json=transaction
    )

    assert response.status_code == 503


# Test unavailable model handling
def test_unavailable_model(monkeypatch, transaction):

    def unavailable(transaction):

        raise RuntimeError("Model is unavailable")

    monkeypatch.setattr(
        hybrid,
        "predict_supervised",
        unavailable
    )

    response = client.post(
        "/predict-hybrid",
        json=transaction
    )

    assert response.status_code == 503


# Test disabled automatic denial
def test_disabled_denial(monkeypatch, transaction):

    config = hybrid.config.copy()
    config["deny_threshold"] = None

    monkeypatch.setattr(hybrid, "config", config)

    mock_models(
        monkeypatch,
        [True, True, True, True],
        0.99
    )

    response = client.post(
        "/predict-hybrid",
        json=transaction
    )

    assert response.status_code == 200
    assert response.json()["decision"] == "VERIFY"